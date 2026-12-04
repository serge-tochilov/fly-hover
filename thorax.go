package main

import (
	"fmt"
	"math"
)

// x is an angular-equivalent strain of the common thorax, normalized to unit
// amplitude in the calibration beat. Only this mode carries mechanical inertia.
type thorax struct {
	x, speed float64
}

type mechanicalRate struct {
	hinge                  [2]vector
	velocity, acceleration float64
}

// Fourth order limits accumulated phase error across the conditioning beats.
// The shorter formulas start the method from the specified initial state.
var adamsBashforth = [4][4]float64{
	{1}, {1.5, -.5}, {23. / 12, -16. / 12, 5. / 12}, {55. / 24, -59. / 24, 37. / 24, -9. / 24},
}

type transmission struct {
	support                                 rootSupport
	offset, linear, quadratic               vector
	viscousLinear, viscousQuadratic         vector
	omega, inertia, stiffness               float64
	intrinsicDrag, driveLoss, amplitudeGain float64
}

type hingeLink struct {
	spring, speedArm, springArm vector
}

// The elastic and viscous linkages have finite leverage and back-drive the
// thorax. A quadratic displacement also transmits twice-per-cycle motion.
func (m *transmission) link(s thorax, q vector, gain float64) hingeLink {
	var l hingeLink
	for j := range q {
		travel := m.offset[j] + m.linear[j]*s.x + m.quadratic[j]*(2*s.x*s.x-1)
		l.spring[j] = m.support.stiffness[j] * (gain*travel - (q[j] - m.support.rest[j]))
		l.springArm[j] = gain * (m.linear[j] + 4*m.quadratic[j]*s.x)
		l.speedArm[j] = gain * (m.viscousLinear[j] + 4*m.viscousQuadratic[j]*s.x)
	}
	return l
}

func (m *transmission) reaction(l hingeLink, s thorax, rate vector) float64 {
	var moment float64
	for j := range rate {
		dashpot := m.support.damping[j] * (l.speedArm[j]*s.speed - rate[j])
		moment -= l.springArm[j]*l.spring[j] + l.speedArm[j]*dashpot
	}
	return moment
}

// Inverse calibration projects the neutral hinge excitation onto one common
// elastic mode and its second harmonic. No neutral angle or torque waveform is
// consulted during forward integration. Higher harmonics of the motion are free.
func fitTransmission(d calibration, h rootSupport, omega float64, table [][13]vector) (transmission, error) {
	m := transmission{support: h, omega: omega}
	n := float64(len(table))
	for i, row := range table {
		phase := 2 * math.Pi * float64(i) / n
		s, c := math.Sincos(phase)
		s2, c2 := math.Sincos(2 * phase)
		for j, t := range row[0] {
			k, b := h.stiffness[j], h.damping[j]
			m.offset[j] += t / (n * k)
			m.linear[j] += 2 * t * c / (n * k)
			m.quadratic[j] += 2 * t * c2 / (n * k)
			m.viscousLinear[j] -= 2 * t * s / (n * b * omega)
			m.viscousQuadratic[j] -= t * s2 / (n * b * omega)
		}
	}
	var reactive, loss float64
	for i := range table {
		phase := 2 * math.Pi * float64(i) / n
		s, c := math.Sincos(phase)
		state := thorax{c, -omega * s}
		q, v := calibrationPose(d.Neutral, omega, phase)
		moment := 2 * m.reaction(m.link(state, q, 1), state, v)
		reactive += 2 * moment * c / n
		loss -= 2 * moment * state.speed / (n * omega * omega)
	}
	// The effective thoracic mass is unmeasured. Express its inertia in units
	// of both wing hinges referred to the common mode at the fundamental.
	const thoraxToHinges = 5
	for j, scale := range d.Inertia {
		a, b := d.Neutral[1][j], d.Neutral[2][j]
		m.inertia += thoraxToHinges * 2 * scale * (a*a + b*b)
	}
	m.stiffness = m.inertia*omega*omega + reactive
	m.intrinsicDrag = .12 * m.inertia * omega
	m.driveLoss = m.intrinsicDrag + loss
	m.amplitudeGain = m.inertia * omega
	if m.inertia <= 0 || m.stiffness <= 0 || m.driveLoss <= 0 {
		return m, fmt.Errorf("invalid loaded thorax fit: inertia %.3g, stiffness %.3g, loss %.3g", m.inertia, m.stiffness, m.driveLoss)
	}
	return m, nil
}

// A reduced stretch-activation drive supplies work along the velocity. Under
// fixed activation its gain falls as the modal amplitude grows. With the
// power neurons silent the muscle supplies no work, even during recoil.
func (m *transmission) muscleTorque(s thorax, power float64) float64 {
	r2 := s.x*s.x + (s.speed/m.omega)*(s.speed/m.omega)
	motorGain := math.Max(0, power*(m.driveLoss+m.amplitudeGain)-m.amplitudeGain*r2)
	return motorGain * s.speed
}

func (m *transmission) acceleration(s thorax, power, reaction float64) float64 {
	return (m.muscleTorque(s, power) - m.intrinsicDrag*s.speed - m.stiffness*s.x + reaction) / m.inertia
}

// The actual mechanical phase selects the steering torque increments. The
// neutral column was used in calibration and is never added to the drive.
func steeringMoment(table [][13]vector, s thorax, omega float64, weights [12]float64) vector {
	phase := math.Atan2(-s.speed/omega, s.x) / (2 * math.Pi)
	p := (phase - math.Floor(phase)) * float64(len(table))
	base := math.Floor(p)
	i := int(base) % len(table)
	next := (i + 1) % len(table)
	f := p - base
	var t vector
	for muscle, weight := range weights {
		for j, a := range table[i][muscle+1] {
			t[j] += weight * (a + f*(table[next][muscle+1][j]-a))
		}
	}
	return t
}
