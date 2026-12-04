package main

import (
	"math"
	"testing"
)

func TestPressureMomentUsesActualRootRotation(t *testing.T) {
	cross := func(a, b vector) vector {
		return vector{a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]}
	}
	q := vector{.7, -.24, 1.03}
	position := vector{-.00037, .00195, -.00011}
	normal := vector{.12, -.07, math.Sqrt(1 - .12*.12 - .07*.07)}
	transform := func(q, p vector) vector {
		f := oriented(vector{q[0] * 180 / math.Pi, q[1] * 180 / math.Pi, q[2] * 180 / math.Pi}, -65)
		n := cross(f.Chord, f.Span)
		var v vector
		for k := range v {
			v[k] = p[0]*f.Chord[k] + p[1]*f.Span[k] + p[2]*n[k]
		}
		return v
	}
	worldNormal := transform(q, normal)
	moment := cross(position, normal)
	for j, axis := range localAxes(q) {
		minus, plus := q, q
		const step = 1e-5
		minus[j] -= step
		plus[j] += step
		a, b := transform(minus, position), transform(plus, position)
		finiteDiff := (dot(b, worldNormal) - dot(a, worldNormal)) / (2 * step)
		if math.Abs(finiteDiff-dot(axis, moment)) > 1e-12 {
			t.Fatalf("pressure moment inconsistent with viewer rotation axis %d", j)
		}
	}
}

func TestPointLoadsAndRootClamp(t *testing.T) {
	c := fixture(t)
	g, err := buildWing(c.Geometry, spanCells, chordCells)
	if err != nil {
		t.Fatal(err)
	}
	e := g.workspace()
	var area float64
	for _, p := range g.panels {
		area += p.area
	}
	if math.Abs(area*1e6-2.45) > .06 {
		t.Fatalf("gridded wing area %.5f mm²", area*1e6)
	}
	const probe = 1e-6
	loadAt := func(row, k int) float64 {
		clear(e.loads)
		i := row*g.stride + k
		e.loads[i] = probe
		g.deflect(e.loads, e.w, e.forces, e.moments)
		for _, w := range e.w[:g.stride] {
			if w != 0 {
				t.Fatal("root moved")
			}
		}
		return probe / e.w[i]
	}
	axis := g.nc / 4
	tip := loadAt(g.ns, axis)
	nearCenter := loadAt(11*g.ns/20, axis)
	trailing := loadAt(11*g.ns/20, g.nc)
	if math.Abs(tip-.02) > 1e-5 || math.Abs(nearCenter-.6) > .12 || trailing >= nearCenter {
		t.Fatalf("spring stiffness %.5f, %.5f, %.5f N/m", tip, nearCenter, trailing)
	}
	t.Logf("area %.3f mm²; point stiffness at tip, 55%% span on spar and trailing edge: %.3f, %.3f, %.3f N/m", area*1e6, tip, nearCenter, trailing)
	// A fixed-free uniform member has tip compliance L³/(3 EI).
	measured := beamCompliance(.002, .002, .00025, func(float64) float64 { return 5e-11 }, false)
	if math.Abs(measured-math.Pow(.002, 3)/(3*5e-11)) > 1e-10 {
		t.Fatal("beam compliance", measured)
	}
}

func TestTorqueAirAndMasslessShapeEquilibrium(t *testing.T) {
	c := fixture(t)
	g, err := buildWing(c.Geometry, spanCells, chordCells)
	if err != nil {
		t.Fatal(err)
	}
	h := supportFor(c.Drive, 2*math.Pi*c.FlyHz)
	q := vector{.6, -.15, .8}
	v := vector{1500, -200, 350}
	inverse := g.workspace()
	if err := inverse.balance(q, vector{}, h.damping, standardAir, &v); err != nil {
		t.Fatal(err)
	}
	net := vector{}
	for j := range v {
		net[j] = h.damping[j]*v[j] - inverse.reaction[j]
	}
	forward := g.workspace()
	for i := range forward.w {
		forward.w[i] = float64(i/g.stride) * 2e-6
	}
	if err := forward.balance(q, net, h.damping, standardAir, nil); err != nil {
		t.Fatal(err)
	}
	if forward.shapeError > shapeTolerance {
		t.Fatal("unbalanced surface", forward.shapeError)
	}
	for j := range v {
		if math.Abs(forward.rate[j]-v[j]) > .06 {
			t.Fatal("rate inverse failed", forward.rate, v)
		}
		if math.Abs(net[j]+forward.reaction[j]-h.damping[j]*forward.rate[j]) > 2e-15 {
			t.Fatal("unbalanced torque")
		}
	}
	for i, z := range forward.w {
		if math.Abs(z-inverse.w[i]) > 1e-7 {
			t.Fatal("numerical starting guess changes equilibrium")
		}
	}
	// Work of the surface tractions equals work of their generalized moment.
	var power float64
	for _, p := range forward.facets {
		power -= p.drag * math.Pow(math.Abs(dot(p.g, forward.rate)), 3)
	}
	if power >= 0 || math.Abs(power-dot(forward.reaction, forward.rate)) > 1e-17 {
		t.Fatal("aerodynamic work", power)
	}
	if err := forward.balance(q, net, h.damping, 0, nil); err != nil {
		t.Fatal(err)
	}
	if forward.reaction != (vector{}) {
		t.Fatal("reaction in vacuum")
	}
	for _, w := range forward.w {
		if w != 0 {
			t.Fatal("strain persists in vacuum")
		}
	}
	// At fixed root pose, the two half strokes push a lightly loaded wing
	// in opposite directions. Crossflow pressure scales quadratically.
	var deflections []float64
	for _, speed := range []float64{50, -50, 100, 0} {
		v := vector{speed, 0, 0}
		if err := forward.balance(vector{}, vector{}, h.damping, standardAir, &v); err != nil {
			t.Fatal(err)
		}
		deflections = append(deflections, forward.w[g.ns*g.stride])
	}
	a, b, c2, rest := deflections[0], deflections[1], deflections[2], deflections[3]
	if a >= 0 || b <= 0 || math.Abs(a/b+1) > .04 || math.Abs(c2/a-4) > .1 || math.Abs(rest) > shapeTolerance {
		t.Fatal("reversed, scaled or stationary flow", deflections)
	}
}

func TestGridRefinementAcrossStroke(t *testing.T) {
	c := fixture(t)
	coarse, err := buildWing(c.Geometry, spanCells, chordCells)
	if err != nil {
		t.Fatal(err)
	}
	fine, err := buildWing(c.Geometry, 2*spanCells, 2*chordCells)
	if err != nil {
		t.Fatal(err)
	}
	a, b := coarse.workspace(), fine.workspace()
	var delta, peak, dt, pt float64
	for i := 0; i < 120; i++ {
		q, v := calibrationPose(c.Drive.Neutral, 2*math.Pi*c.FlyHz, 2*math.Pi*float64(i)/120)
		for _, e := range []*equilibrium{a, b} {
			if err := e.balance(q, vector{}, vector{}, standardAir, &v); err != nil {
				t.Fatal(err)
			}
		}
		for j := 0; j <= coarse.ns; j++ {
			for k := 0; k <= coarse.nc; k++ {
				p := b.w[2*j*fine.stride+2*k]
				peak = math.Max(peak, math.Abs(p))
				delta = math.Max(delta, math.Abs(a.w[j*coarse.stride+k]-p))
			}
		}
		for j, x := range a.reaction {
			pt = math.Max(pt, math.Abs(b.reaction[j]))
			dt = math.Max(dt, math.Abs(b.reaction[j]-x))
		}
	}
	t.Logf("double both grid dimensions: max common-node discrepancy %.2f µm (%.2f%% of peak); air torque %.2f%% of peak", delta*1e6, 100*delta/peak, 100*dt/pt)
	if delta/peak > .065 || dt/pt > .04 {
		t.Fatal("spatial grid needs refinement")
	}
}
