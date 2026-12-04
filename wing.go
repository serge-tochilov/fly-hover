package main

import (
	"encoding/json"
	"fmt"
	"math"
)

// A massless grillage in SI units. Each span station shares a bending and
// twisting spar with its neighbours. Both chordwise cantilevers carry their
// own distributed loads. The root is clamped and the outer edges are free.
const (
	spanCells      = 20
	chordCells     = 8
	standardAir    = 1.225 // kg/m³, dry sea-level reference
	normalDrag     = 2.0   // assumed broadside coefficient of the crossflow law
	axisFraction   = 0.25  // fraction of chord from the leading edge
	shapeTolerance = 2e-8  // m, largest nodal equilibrium discrepancy
)

type layout struct {
	// [span, leading x, trailing x] in mm, with rows at uniform span intervals.
	Rows   [][3]float64 `json:"rows"`
	Chords int          `json:"chords"`
}

type panel struct {
	node                     int
	x, y, area, width, sweep float64
}

type wingGrid struct {
	layout                layout
	ns, nc, stride, count int
	dy                    float64
	panels                []panel
	arm                   []float64 // signed chordwise distance from the elastic axis
	bend, twist, rib      []float64 // static compliance matrices in physical units
}

type wingOutline struct {
	Wing  [][2]float64
	Faces [][3]int
}

func buildWing(raw json.RawMessage, ns, nc int) (*wingGrid, error) {
	var shape wingOutline
	if err := json.Unmarshal(raw, &shape); err != nil {
		return nil, err
	}
	if ns < 4 || nc < 4 || nc%4 != 0 || len(shape.Faces) == 0 {
		return nil, fmt.Errorf("invalid wing grid or outline")
	}
	span := 0.
	for _, p := range shape.Wing {
		span = math.Max(span, p[1])
	}
	for _, f := range shape.Faces {
		for _, i := range f {
			if i < 0 || i >= len(shape.Wing) {
				return nil, fmt.Errorf("invalid outline index %d", i)
			}
		}
	}
	if span <= 0 {
		return nil, fmt.Errorf("empty wing span")
	}
	g := &wingGrid{ns: ns, nc: nc, stride: nc + 1, count: (ns + 1) * (nc + 1), dy: span * 1e-3 / float64(ns)}
	g.layout = layout{make([][3]float64, ns+1), nc}
	g.arm = make([]float64, g.count)
	// Intersect the union outline once per row. The original rendering panels
	// overlap in places; the aerodynamic surface must count that area once.
	for j := 0; j <= ns; j++ {
		y := span * (float64(j) / float64(ns))
		lo, hi := math.Inf(1), math.Inf(-1)
		for _, f := range shape.Faces {
			for k, id := range f {
				a, b := shape.Wing[id], shape.Wing[f[(k+1)%3]]
				if a[1] == y {
					lo = math.Min(lo, a[0])
					hi = math.Max(hi, a[0])
				}
				if (a[1]-y)*(b[1]-y) < 0 {
					x := a[0] + (b[0]-a[0])*(y-a[1])/(b[1]-a[1])
					lo = math.Min(lo, x)
					hi = math.Max(hi, x)
				}
			}
		}
		if hi < lo || (j > 0 && j < ns && hi == lo) {
			return nil, fmt.Errorf("missing wing outline at %g mm", y)
		}
		g.layout.Rows[j] = [3]float64{y, hi, lo}
		for k := 0; k <= nc; k++ {
			g.arm[j*g.stride+k] = (hi - lo) * 1e-3 * (axisFraction - float64(k)/float64(nc))
		}
	}
	for j := 0; j < ns; j++ {
		a, b := g.layout.Rows[j], g.layout.Rows[j+1]
		for k := 0; k < nc; k++ {
			u := (float64(k) + .5) / float64(nc)
			x0, x1 := a[1]+u*(a[2]-a[1]), b[1]+u*(b[2]-b[1])
			width := .0005 * (a[1] - a[2] + b[1] - b[2]) / float64(nc)
			g.panels = append(g.panels, panel{j*g.stride + k, .0005 * (x0 + x1), .0005 * (a[0] + b[0]), width * g.dy, width, (x1 - x0) * .001 / g.dy})
		}
	}
	g.buildCompliance()
	return g, nil
}

// Compliance between two point loads on a clamped beam. Integrate the
// product of their bending moment diagrams, or unit torque diagrams for GJ.
// Two Gauss points per interval also integrate a uniform beam exactly.
func beamCompliance(a, b, h float64, rigidity func(float64) float64, torsion bool) float64 {
	end := math.Min(a, b)
	total := 0.
	for start := 0.; start < end; {
		next := math.Min(end, start+h)
		mid, half := (start+next)*.5, (next-start)*.5
		for _, d := range [2]float64{-.5773502691896258, .5773502691896258} {
			x := mid + d*half
			v := half / rigidity(x)
			if !torsion {
				v *= (a - x) * (b - x)
			}
			total += v
		}
		start = next
	}
	return total
}

func (g *wingGrid) buildCompliance() {
	L := float64(g.ns) * g.dy
	relative := func(y float64) float64 { return .004 + .996*math.Pow(math.Max(0, 1-y/L), 4.6) }
	// Fit the end-load compliance to 0.02 N/m. A point load at 0.56 span
	// gives about 0.6 N/m with this taper (Wehmann et al., 2019).
	scale := .02 * beamCompliance(L, L, g.dy, relative, false)
	ei := func(y float64) float64 { return scale * relative(y) }
	gj := func(y float64) float64 { return .45 * ei(y) }
	n := g.ns + 1
	g.bend = make([]float64, n*n)
	g.twist = make([]float64, n*n)
	g.rib = make([]float64, n*g.stride*g.stride)
	for j := 0; j < n; j++ {
		y := float64(j) * g.dy
		for l := 0; l < n; l++ {
			g.bend[j*n+l] = beamCompliance(y, float64(l)*g.dy, g.dy, ei, false)
			g.twist[j*n+l] = beamCompliance(y, float64(l)*g.dy, g.dy, gj, true)
		}
		r := g.layout.Rows[j]
		chord := (r[1] - r[2]) * 1e-3
		if j == 0 || chord == 0 {
			continue
		}
		for k := 0; k <= g.nc; k++ {
			a := g.arm[j*g.stride+k]
			// Section flexural rigidity is plate rigidity times tributary
			// width. Leading-edge tissue is stiffer than the trailing sheet.
			eic := func(x float64) float64 {
				u := axisFraction - math.Copysign(x, a)/chord
				return 3e-8 * g.dy * (1.4 - .8*y/L) * (1 + 4*math.Pow(1-u, 3))
			}
			for m := 0; m <= g.nc; m++ {
				b := g.arm[j*g.stride+m]
				if a*b <= 0 {
					continue
				}
				g.rib[(j*g.stride+k)*g.stride+m] = beamCompliance(math.Abs(a), math.Abs(b), chord/float64(g.nc), eic, false)
			}
		}
	}
}

func (g *wingGrid) deflect(loads, w, forces, moments []float64) {
	n := g.ns + 1
	for j := 0; j < n; j++ {
		var f, t float64
		for k := 0; k < g.stride; k++ {
			i := j*g.stride + k
			f += loads[i]
			t += loads[i] * g.arm[i]
		}
		forces[j], moments[j] = f, t
	}
	for j := 0; j < n; j++ {
		var bend, twist float64
		for l := 0; l < n; l++ {
			bend += g.bend[j*n+l] * forces[l]
			twist += g.twist[j*n+l] * moments[l]
		}
		base := j * g.stride
		for k := 0; k < g.stride; k++ {
			i := base + k
			z := bend + g.arm[i]*twist
			row := g.rib[i*g.stride : (i+1)*g.stride]
			for m, c := range row {
				z += c * loads[base+m]
			}
			w[i] = z
		}
	}
}
