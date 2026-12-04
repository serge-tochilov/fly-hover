package main

import (
	"encoding/json"
	"math"
	"testing"
)

func fixture(t *testing.T) capture {
	t.Helper()
	var c capture
	if err := json.Unmarshal(recording, &c); err != nil {
		t.Fatal(err)
	}
	return c
}

func TestMeasuredPoseAgainstArchivedPython(t *testing.T) {
	c := fixture(t)
	if len(c.Samples) != 1287 {
		t.Fatal(len(c.Samples))
	}
	f := pose(c.Samples[322], c.StrokeOffsetDeg, c.PlaneDeg)
	want := []vector{{.617106401034, .524769621986, .586341652660}, {-.616078423122, .785772449673, -.054854661593}}
	for i, v := range []vector{f.Chord, f.Span} {
		for axis := range v {
			if math.Abs(v[axis]-want[i][axis]) > 1e-11 {
				t.Fatal("rotation convention changed", v)
			}
		}
	}
}

func TestCausalMotorAdmission(t *testing.T) {
	cells := []cell{{Side: 0, Muscle: 0, Ticks: []int{10000}}, {Side: 1, Muscle: -1, Ticks: []int{10000}}}
	state := make([]filterState, len(cells))
	for tick := 10000; tick <= 10002; tick++ {
		drive := neuralDrive(tick, cells, state)
		if (drive[0].steering[0] > 0) != (tick == 10002) || (drive[1].power > 0) != (tick == 10002) {
			t.Fatal("unexpected first effect", tick, drive)
		}
	}
}

func TestStandardAirNeutralTorqueRecoversRobotKinematics(t *testing.T) {
	c := fixture(t)
	d := c.Drive
	w := 2 * math.Pi * c.FlyHz
	const steps = 500
	g, err := buildWing(c.Geometry, spanCells, chordCells)
	if err != nil {
		t.Fatal(err)
	}
	h := supportFor(d, w)
	table, err := torqueLibrary(d, h, g, w, steps)
	if err != nil {
		t.Fatal(err)
	}
	e := g.workspace()
	q, prev := calibrationPose(d.Neutral, w, 0)
	var largest float64
	for i := 0; i < 2*steps; i++ {
		want, _ := calibrationPose(d.Neutral, w, 2*math.Pi*float64(i%steps)/steps)
		net := table[i%steps][0]
		for j := range q {
			net[j] -= h.stiffness[j] * (q[j] - h.rest[j])
			largest = math.Max(largest, math.Abs(want[j]-q[j])*180/math.Pi)
		}
		if err := e.balance(q, net, h.damping, standardAir, nil); err != nil {
			t.Fatal(err)
		}
		for j, v := range e.rate {
			q[j] += (1.5*v - .5*prev[j]) / (c.FlyHz * steps)
		}
		prev = e.rate
	}
	t.Logf("neutral inverse/forward replay max %.4f°", largest)
	if largest > .09 {
		t.Fatalf("neutral angle discrepancy %.4f°", largest)
	}
}

func TestTimeStepRefinement(t *testing.T) {
	c := fixture(t)
	a, err := simulate(c, 100, 10, standardAir, false)
	if err != nil {
		t.Fatal(err)
	}
	b, err := simulate(c, 100, 20, standardAir, false)
	if err != nil {
		t.Fatal(err)
	}
	var maxErr, flexErr float64
	for side, wing := range [][]frame{a.Left, a.Right} {
		fine := [][]frame{b.Left, b.Right}[side]
		for i, f := range wing {
			for j, v := range f.Angles {
				maxErr = math.Max(maxErr, math.Abs(v-fine[2*i].Angles[j]))
			}
			for j, v := range f.Flex {
				flexErr = math.Max(flexErr, .1*math.Abs(float64(v-fine[2*i].Flex[j])))
			}
		}
	}
	t.Logf("5 vs 10 µs: max %.5f°, max displacement change %.2f µm", maxErr, flexErr)
	if maxErr > .1 || flexErr > 1.5 {
		t.Fatal("mechanical timestep needs refinement")
	}
}

func TestLateralMotorInputThroughCommonThorax(t *testing.T) {
	base := fixture(t)
	original, err := simulate(base, 100, 10, standardAir, false)
	if err != nil {
		t.Fatal(err)
	}
	for _, role := range []string{"power", "steering"} {
		c := fixture(t)
		for i, m := range c.Drive.Cells {
			if m.Side != 0 || (m.Muscle < 0) != (role == "power") {
				continue
			}
			for n, tick := range m.Ticks {
				if tick >= driveStart {
					c.Drive.Cells[i].Ticks = m.Ticks[:n]
					break
				}
			}
		}
		changed, err := simulate(c, 100, 10, standardAir, false)
		if err != nil {
			t.Fatal(err)
		}
		var delta, other float64
		for i, f := range changed.Left {
			for j, v := range f.Angles {
				delta = math.Max(delta, math.Abs(v-original.Left[i].Angles[j]))
				other = math.Max(other, math.Abs(changed.Right[i].Angles[j]-original.Right[i].Angles[j]))
			}
		}
		if delta < .01 {
			t.Fatalf("%s input left the animation unchanged", role)
		}
		if role == "power" {
			lo, hi := changed.Left[0].Angles[0], changed.Left[0].Angles[0]
			for _, f := range changed.Left {
				lo = math.Min(lo, f.Angles[0])
				hi = math.Max(hi, f.Angles[0])
			}
			if hi-lo > 1 {
				t.Fatal("stroke persisted after power removal", hi-lo)
			}
			for _, f := range changed.Left {
				for _, z := range f.Flex {
					if math.Abs(float64(z)) > 3 {
						t.Fatal("unilateral power interruption failed for wing shape")
					}
				}
			}
			t.Logf("left stroke span after power removal %.3f°", hi-lo)
		}
		if other <= 0 || changed.Right[0].Angles == changed.Left[0].Angles {
			t.Fatal("expected mechanical feedback through the thorax and distinct lateral hinge responses")
		}
		t.Logf("%s interruption maximum angle change, ipsilateral %.4f°, contralateral %.4f°", role, delta, other)
	}
}

func harmonic(frames []frame, axis, order int) (amplitude, phase float64) {
	var cosPart, sinPart float64
	for i, f := range frames {
		s, c := math.Sincos(2 * math.Pi * float64(i*order) / float64(len(frames)))
		cosPart += f.Angles[axis] * c
		sinPart += f.Angles[axis] * s
	}
	return 2 * math.Hypot(cosPart, sinPart) / float64(len(frames)), math.Atan2(sinPart, cosPart)
}

func TestHingeTransmissionReturnsSpringWork(t *testing.T) {
	c := fixture(t)
	omega := 2 * math.Pi * c.FlyHz
	h := supportFor(c.Drive, omega)
	g, err := buildWing(c.Geometry, spanCells, chordCells)
	if err != nil {
		t.Fatal(err)
	}
	table, err := torqueLibrary(c.Drive, h, g, omega, 150)
	if err != nil {
		t.Fatal(err)
	}
	m, err := fitTransmission(c.Drive, h, omega, table)
	if err != nil {
		t.Fatal(err)
	}
	s := thorax{.63, -700}
	q, rate := vector{.7, .2, -.4}, vector{-400, -100, 500}
	l := m.link(s, q, 1.15)
	power := m.reaction(l, s, rate) * s.speed
	var storage, heat float64
	for j, v := range rate {
		relative := l.speedArm[j]*s.speed - v
		power += (l.spring[j] + h.damping[j]*relative) * v
		storage += l.spring[j] * (l.springArm[j]*s.speed - v)
		heat += h.damping[j] * relative * relative
	}
	if math.Abs(power+storage+heat) > 1e-16 || heat <= 0 {
		t.Fatalf("link power balance %.4g W", power+storage+heat)
	}
	// At zero muscle drive positive stored kinetic energy can only dissipate
	// through the intrinsic damper when the external link reaction is zero.
	energyRate := (m.inertia*m.acceleration(s, 0, 0) + m.stiffness*s.x) * s.speed
	if math.Abs(energyRate+m.intrinsicDrag*s.speed*s.speed) > 1e-16 {
		t.Fatal("unpowered thorax powered itself")
	}
	// With a purely sinusoidal displacement, an even linkage term loads the
	// deviation spring twice. Removing that term removes the second harmonic
	// from the transmitted excitation before hinge and air dynamics.
	deviation2 := func(linkage transmission) float64 {
		var cosine, sine float64
		for i := range table {
			phase := 2 * math.Pi * float64(i) / float64(len(table))
			v, x := math.Sincos(phase)
			drive := thorax{x, -omega * v}
			link := linkage.link(drive, h.rest, 1)
			torque := link.spring[1] + h.damping[1]*link.speedArm[1]*drive.speed
			s2, c2 := math.Sincos(2 * phase)
			cosine += torque * c2
			sine += torque * s2
		}
		return 2 * math.Hypot(cosine, sine) / float64(len(table))
	}
	full := deviation2(m)
	m.quadratic, m.viscousQuadratic = vector{}, vector{}
	if full < 1e-12 || deviation2(m) > 1e-8*full {
		t.Fatal("incorrect harmonic generation in deviation linkage")
	}
}

func TestPassiveHingesLockToTonicThoracicDrive(t *testing.T) {
	c := fixture(t)
	// Constant, symmetric activation after conditioning. No steering neuron
	// supplies a periodic signal or a second-harmonic command.
	var ticks []int
	for i := 10000; i < 30000; i++ {
		ticks = append(ticks, i)
	}
	c.Drive.Cells = []cell{{Muscle: -1, Side: 0, Ticks: ticks}, {Muscle: -1, Side: 1, Ticks: ticks}}
	var firstPhase [3]float64
	for _, beat := range []int{26, 45} {
		b, err := simulate(c, beat, 10, standardAir, true)
		if err != nil {
			t.Fatal(err)
		}
		if !b.FullCycle || math.Abs(1/b.Duration-c.FlyHz) > .10*c.FlyHz {
			t.Fatalf("tonic drive period %.6g s", b.Duration)
		}
		strokeAmp, strokePhase := harmonic(b.Left, 0, 1)
		devAmp, devPhase := harmonic(b.Left, 1, 1)
		devAmp2, devPhase2 := harmonic(b.Left, 1, 2)
		pitchAmp, pitchPhase := harmonic(b.Left, 2, 1)
		if strokeAmp < 30 || devAmp < 2 || devAmp2 < 2 || pitchAmp < 20 {
			t.Fatalf("lost passive motion: %.2f %.2f %.2f %.2f", strokeAmp, devAmp, devAmp2, pitchAmp)
		}
		for i, f := range b.Left {
			if f.Load.Steering != (vector{}) || f.Angles != b.Right[i].Angles {
				t.Fatal("asymmetry or steering under symmetric tonic drive")
			}
		}
		phases := [3]float64{devPhase - strokePhase, devPhase2 - 2*strokePhase, pitchPhase - strokePhase}
		if beat == 26 {
			firstPhase = phases
		} else {
			for i, p := range phases {
				if math.Abs(math.Remainder(p-firstPhase[i], 2*math.Pi)) > .04 {
					t.Fatalf("hinge phase drifted: %v vs %v", firstPhase, phases)
				}
			}
		}
		t.Logf("tonic drive %.2f Hz; stroke %.2f°, deviation f/2f %.2f°/%.2f°, pitch %.2f°; phase offsets %.1f°/%.1f°/%.1f°", 1/b.Duration, strokeAmp, devAmp, devAmp2, pitchAmp, phases[0]*180/math.Pi, phases[1]*180/math.Pi, phases[2]*180/math.Pi)
	}
}
