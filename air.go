package main

import (
	"fmt"
	"math"
)

// The three generalized rotation axes expressed in the moving wing-root
// frame. Projecting r×force on these axes preserves virtual work for the
// actual ordered rotations, including during rapid wing pitch reversal.
func localAxes(q vector) [3]vector {
	st, ct := math.Sincos(q[1])
	se, ce := math.Sincos(q[2])
	return [3]vector{{ce * ct, st, se * ct}, {se, 0, -ce}, {0, 1, 0}}
}

func dot(a, b vector) float64 { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }

type facet struct {
	g        vector // normal velocity per unit generalized angular rate
	drag, nz float64
}
type equilibrium struct {
	grid                             *wingGrid
	w, trial, loads, forces, moments []float64
	facets                           []facet
	rate, reaction                   vector
	shapeError                       float64
}

func (g *wingGrid) workspace() *equilibrium {
	return &equilibrium{grid: g, w: make([]float64, g.count), trial: make([]float64, g.count),
		loads: make([]float64, g.count), forces: make([]float64, g.ns+1), moments: make([]float64, g.ns+1),
		facets: make([]facet, len(g.panels))}
}

func (e *equilibrium) orientFacets(axes [3]vector, rho float64) {
	g := e.grid
	for i, p := range g.panels {
		k := p.node
		next := k + g.stride
		a, b, c, d := e.w[k], e.w[k+1], e.w[next], e.w[next+1]
		zx := .5 * (a - b + c - d) / p.width
		zy := .5*(c+d-a-b)/g.dy - zx*p.sweep
		nz := 1 / math.Sqrt(1+zx*zx+zy*zy)
		z := (a + b + c + d) * .25
		// r × n, where n is the unit normal to the current panel.
		m := vector{(p.y + z*zy) * nz, (-p.x - z*zx) * nz, (p.y*zx - p.x*zy) * nz}
		e.facets[i] = facet{vector{dot(axes[0], m), dot(axes[1], m), dot(axes[2], m)}, .5 * rho * normalDrag * p.area / nz, nz}
	}
}

// Solve (B + nonlinear crossflow resistance) v = applied torque minus the
// root spring torque. For fixed shape this is a strictly convex dissipation
// problem. Its 3×3 Jacobian is symmetric positive definite.
func (e *equilibrium) solveRate(net, damping vector) error {
	for iter := 0; iter < 24; iter++ {
		v := e.rate
		r := vector{damping[0]*v[0] - net[0], damping[1]*v[1] - net[1], damping[2]*v[2] - net[2]}
		a, d, f := damping[0], damping[1], damping[2]
		b, c, h := 0., 0., 0.
		for _, p := range e.facets {
			speed := dot(p.g, v)
			resist := p.drag * math.Abs(speed)
			force := resist * speed
			x, y, z := p.g[0], p.g[1], p.g[2]
			r[0] += force * x
			r[1] += force * y
			r[2] += force * z
			s := 2 * resist
			a += s * x * x
			b += s * x * y
			c += s * x * z
			d += s * y * y
			h += s * y * z
			f += s * z * z
		}
		if math.Max(math.Abs(r[0]), math.Max(math.Abs(r[1]), math.Abs(r[2]))) < 1e-15 {
			return nil
		}
		// LDLᵀ elimination in the order stroke, deviation, pitch.
		d -= b * b / a
		h -= b * c / a
		f -= c * c / a
		r[1] -= b * r[0] / a
		r[2] -= c * r[0] / a
		dz := (r[2] - h*r[1]/d) / (f - h*h/d)
		dy := (r[1] - h*dz) / d
		e.rate = vector{v[0] - (r[0]-b*dy-c*dz)/a, v[1] - dy, v[2] - dz}
	}
	return fmt.Errorf("root torque equilibrium did not converge")
}

func (e *equilibrium) distributePressure() {
	clear(e.loads)
	e.reaction = vector{}
	for i, p := range e.facets {
		speed := dot(p.g, e.rate)
		f := -p.drag * math.Abs(speed) * speed
		for j := range e.reaction {
			e.reaction[j] += f * p.g[j]
		}
		k := e.grid.panels[i].node
		share := .25 * f * p.nz
		e.loads[k] += share
		e.loads[k+1] += share
		e.loads[k+e.grid.stride] += share
		e.loads[k+e.grid.stride+1] += share
	}
}

// A prescribed rate is used only for inverse calibration. Forward replay
// supplies net torque and obtains the rate from equilibrium. The incoming
// shape is a numerical starting guess. No previous strain enters the law.
func (e *equilibrium) balance(q, net, damping vector, rho float64, prescribed *vector) error {
	if prescribed != nil {
		e.rate = *prescribed
	}
	if rho == 0 {
		clear(e.w)
		clear(e.loads)
		e.reaction = vector{}
		e.shapeError = 0
		if prescribed == nil {
			for j := range e.rate {
				e.rate[j] = net[j] / damping[j]
			}
		}
		return nil
	}
	axes := localAxes(q)
	previous := math.Inf(1)
	mix := 1.
	for iter := 0; iter < 64; iter++ {
		e.orientFacets(axes, rho)
		if prescribed == nil {
			if err := e.solveRate(net, damping); err != nil {
				return err
			}
		}
		e.distributePressure()
		e.grid.deflect(e.loads, e.trial, e.forces, e.moments)
		largest := 0.
		for i, v := range e.trial {
			largest = math.Max(largest, math.Abs(v-e.w[i]))
		}
		if largest <= shapeTolerance {
			e.shapeError = largest
			return nil
		}
		if largest > previous*.95 {
			mix = math.Max(.20, mix*.65)
		}
		for i, v := range e.trial {
			e.w[i] += mix * (v - e.w[i])
		}
		previous = largest
	}
	return fmt.Errorf("wing equilibrium did not converge (%.3g µm nodal residual)", previous*1e6)
}
