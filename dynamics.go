package main

import (
	"fmt"
	"math"
)

// All integration and torque calibration use SI units and radians.
const (
	neuralDT          = 0.0001
	driveStart        = 20000
	ticksPerBeat      = 50
	calibrationPhases = 500
	dampingRatio      = 0.35
	steerGain         = 0.05
)

type cell struct {
	SourceID int   `json:"sourceId"`
	Side     int   `json:"side"`
	Muscle   int   `json:"muscle"` // -1 for a lateralized indirect power motor
	Ticks    []int `json:"ticks"`
}
type calibration struct {
	Cells   []cell
	Inertia vector
	Neutral []vector
	Effects [][]vector
}

type load struct {
	Spring    vector `json:"spring"`    // elastic linkage on the wing, nN m
	Steering  vector `json:"steering"`  // direct steering, nN m
	AirTorque vector `json:"airTorque"` // reaction of air on wing, nN m
}
type neuralBeat struct {
	Start      float64        `json:"start"`
	Duration   float64        `json:"duration"`
	FullCycle  bool           `json:"fullCycle"`
	Grid       layout         `json:"grid"`
	AirDensity float64        `json:"airDensity"`
	Left       []frame        `json:"left"`
	Right      []frame        `json:"right"`
	Spikes     [2][]spikeMark `json:"spikes"`
}
type spikeMark struct {
	Phase  float64 `json:"phase"`
	Source int     `json:"source"`
	Power  bool    `json:"power"`
}
type drive struct {
	power    float64
	steering [12]float64
}
type filterState struct {
	next          int
	first, second float64
}

// Source row t represents a completed neural tick. The MF3 convention
// first lets its filtered activation drive a mechanical interval at t+2.
func neuralDrive(tick int, cells []cell, states []filterState) [2]drive {
	var sides [2]drive
	var powerCells [2]int
	ar, ad := math.Exp(-neuralDT/.001), math.Exp(-neuralDT/.010)
	peakTime := math.Log(10) / (1/.001 - 1/.010)
	peakScale := .05 / (math.Exp(-peakTime/.010) - math.Exp(-peakTime/.001))
	p1, p2 := math.Exp(-neuralDT/.006), math.Exp(-neuralDT/.080)
	for i, c := range cells {
		s := &states[i]
		event := 0.
		if s.next < len(c.Ticks) && c.Ticks[s.next] == tick-2 {
			event = 1
			s.next++
		}
		side := &sides[c.Side]
		if c.Muscle < 0 {
			s.first = p1*s.first + (1-p1)*event/neuralDT
			s.second = p2*s.second + (1-p2)*s.first
			side.power += s.second
			powerCells[c.Side]++
		} else {
			s.first = ar * (s.first + event)
			s.second = ad * (s.second + event)
			side.steering[c.Muscle] = math.Min(1, (s.second-s.first)*peakScale)
		}
	}
	for i := range sides {
		if powerCells[i] > 0 {
			sides[i].power /= float64(powerCells[i])
		}
	}
	return sides
}

func accumulateReference(ref *[2]drive, signal [2]drive) {
	for side, s := range signal {
		ref[side].power += s.power / 5000
		for j, v := range s.steering {
			ref[side].steering[j] += v / 5000
		}
	}
}

func normalizedDrive(signal, reference [2]drive) (power float64, lateral [2]float64, weights [2][12]float64) {
	ref := (reference[0].power + reference[1].power) / 2
	power = (signal[0].power + signal[1].power) / (2 * ref)
	for side, s := range signal {
		if power > 0 {
			lateral[side] = s.power / (ref * power)
		}
		for j, a := range s.steering {
			weights[side][j] = steerGain * (a - reference[side].steering[j]) * s.power / ref
		}
	}
	return
}

func calibrationPose(coeff []vector, omega, phase float64) (q, rate vector) {
	q = coeff[0]
	for h := 1; 2*h < len(coeff); h++ {
		n := float64(h)
		s, c := math.Sincos(n * phase)
		for j := range q {
			a, b := coeff[2*h-1][j], coeff[2*h][j]
			q[j] += a*c + b*s
			rate[j] += omega * n * (-a*s + b*c)
		}
	}
	return q, rate
}

type rootSupport struct{ rest, stiffness, damping vector }

func supportFor(d calibration, omega float64) rootSupport {
	h := rootSupport{rest: d.Neutral[0]}
	for j, scale := range d.Inertia {
		// Retain the effective stiffness and viscosity of the previous hinge.
		// Its source inertia is used only to set these two parameter scales.
		h.stiffness[j] = scale * omega * omega
		h.damping[j] = 2 * dampingRatio * omega * scale
	}
	return h
}

func torqueLibrary(d calibration, h rootSupport, g *wingGrid, omega float64, n int) ([][13]vector, error) {
	table := make([][13]vector, n)
	for channel := 0; channel <= len(d.Effects); channel++ {
		e := g.workspace()
		for i := range table {
			phase := 2 * math.Pi * float64(i) / float64(n)
			q, v := calibrationPose(d.Neutral, omega, phase)
			if channel > 0 {
				dq, dv := calibrationPose(d.Effects[channel-1], omega, phase)
				for j := range q {
					q[j] += dq[j]
					v[j] += dv[j]
				}
			}
			if err := e.balance(q, vector{}, h.damping, standardAir, &v); err != nil {
				return nil, fmt.Errorf("torque calibration channel %d phase %d: %w", channel, i, err)
			}
			for j := range q {
				t := h.stiffness[j]*(q[j]-h.rest[j]) + h.damping[j]*v[j] - e.reaction[j]
				if channel > 0 {
					t -= table[i][0][j]
				}
				table[i][channel][j] = t
			}
		}
	}
	return table, nil
}

func simulate(c capture, beat, substeps int, rho float64, alignCycle bool) (neuralBeat, error) {
	if beat < 0 || beat >= 200 || substeps < 1 || rho < 0 || math.IsInf(rho, 0) || math.IsNaN(rho) {
		return neuralBeat{}, fmt.Errorf("invalid beat, substep count, or air density")
	}
	d := c.Drive
	if len(d.Neutral) < 3 || len(d.Neutral)%2 == 0 || len(d.Effects) != 12 || c.FlyHz != 200 {
		return neuralBeat{}, fmt.Errorf("incomplete wing calibration")
	}
	for _, curve := range d.Effects {
		if len(curve) != len(d.Neutral) {
			return neuralBeat{}, fmt.Errorf("steering and neutral calibration harmonics differ")
		}
	}
	for _, i := range d.Inertia {
		if i <= 0 {
			return neuralBeat{}, fmt.Errorf("nonpositive hinge support scale")
		}
	}
	n := ticksPerBeat * substeps
	omega := 2 * math.Pi * c.FlyHz
	h := supportFor(d, omega)
	g, err := buildWing(c.Geometry, spanCells, chordCells)
	if err != nil {
		return neuralBeat{}, err
	}
	table, err := torqueLibrary(d, h, g, omega, calibrationPhases)
	if err != nil {
		return neuralBeat{}, err
	}
	mode, err := fitTransmission(d, h, omega, table)
	if err != nil {
		return neuralBeat{}, err
	}
	states := make([]filterState, len(d.Cells))
	var reference [2]drive
	positions := [2]vector{h.rest, h.rest}
	air := [2]*equilibrium{g.workspace(), g.workspace()}
	var history [4]mechanicalRate
	order := 0
	start := driveStart + beat*ticksPerBeat
	first, last := start, start+ticksPerBeat
	if alignCycle {
		first = max(driveStart, first-2*ticksPerBeat)
		last = min(30000, last+2*ticksPerBeat)
	}
	out := neuralBeat{Grid: g.layout, AirDensity: rho}
	var crossings []int
	osc := thorax{x: .02} // small initial elastic displacement seeds self-excitation
	dt := neuralDT / float64(substeps)
	for tick := 10000; tick < last; tick++ {
		signal := neuralDrive(tick, d.Cells, states)
		if tick < driveStart {
			if tick >= 15000 {
				accumulateReference(&reference, signal)
			}
			continue
		}
		if tick == driveStart && reference[0].power+reference[1].power <= 0 {
			return neuralBeat{}, fmt.Errorf("conditioning interval has no power drive")
		}
		power, lateral, weights := normalizedDrive(signal, reference)
		for step := 0; step < substeps; step++ {
			copy(history[1:], history[:3])
			order = min(order+1, len(history))
			reaction := 0.
			for side := range signal {
				steering := steeringMoment(table, osc, omega, weights[side])
				var net vector
				q := positions[side]
				e := air[side]
				link := mode.link(osc, q, lateral[side])
				for j := range net {
					net[j] = link.spring[j] + h.damping[j]*link.speedArm[j]*osc.speed + steering[j]
				}
				if err := e.balance(q, net, h.damping, rho, nil); err != nil {
					return neuralBeat{}, fmt.Errorf("side %d at %.6f s: %w", side, (float64(tick)+float64(step)/float64(substeps))*neuralDT, err)
				}
				reaction += mode.reaction(link, osc, e.rate)
				if tick >= first {
					var angles vector
					l := load{}
					for j := range net {
						angles[j] = q[j] * 180 / math.Pi
						l.Spring[j] = link.spring[j] * 1e9
						l.Steering[j] = steering[j] * 1e9
						l.AirTorque[j] = e.reaction[j] * 1e9
					}
					fr := oriented(angles, c.PlaneDeg)
					fr.Load = &l
					// The browser stores each node's displacement in 0.1 µm.
					fr.Flex = make([]int32, len(e.w))
					for i, z := range e.w {
						fr.Flex[i] = int32(math.Round(z * 1e7))
					}
					if side == 0 {
						out.Left = append(out.Left, fr)
					} else {
						out.Right = append(out.Right, fr)
					}
				}
				history[0].hinge[side] = e.rate
			}
			history[0].velocity = osc.speed
			history[0].acceleration = mode.acceleration(osc, power, reaction)
			oldX := osc.x
			for i, b := range adamsBashforth[order-1][:order] {
				weight := dt * b
				r := &history[i]
				for side := range positions {
					for j, v := range r.hinge[side] {
						positions[side][j] += weight * v
					}
				}
				osc.x += weight * r.velocity
				osc.speed += weight * r.acceleration
			}
			if osc.x >= 0 && oldX < 0 && osc.speed > .01*omega && tick >= first {
				crossings = append(crossings, (tick-first)*substeps+step+1)
			}
		}
	}
	lo := (start - first) * substeps
	hi := lo + n
	mid := (lo + hi) / 2
	if alignCycle {
		best := len(out.Left)
		for i := 1; i < len(crossings); i++ {
			a, b := crossings[i-1], crossings[i]
			if distance := int(math.Abs(float64((a+b)/2 - mid))); distance < best {
				lo, hi, best = a, b, distance
				out.FullCycle = true
			}
		}
	}
	out.Left, out.Right = out.Left[lo:hi], out.Right[lo:hi]
	out.Start = float64(first)*neuralDT + float64(lo)*dt
	out.Duration = float64(hi-lo) * dt
	for _, c := range d.Cells {
		for _, t := range c.Ticks {
			at := (t - first) * substeps
			if at >= lo && at < hi {
				out.Spikes[c.Side] = append(out.Spikes[c.Side], spikeMark{float64(at-lo) / float64(hi-lo), c.SourceID, c.Muscle < 0})
			}
		}
	}
	return out, nil
}
