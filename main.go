// Wingbeat Lab serves or exports one motor-driven wingbeat and its robot reference.
package main

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"math"
	"net/http"
	"os"
	"strings"
	"time"
)

//go:embed data/recording.json
var recording []byte

//go:embed web/shell.html
var shell string

//go:embed web/style.css
var style string

//go:embed NOTICE.txt
var notices string

type vector [3]float64

type capture struct {
	File            string          `json:"file"`
	Beat            int             `json:"beat"`
	Beats           int             `json:"beats"`
	FlyHz           float64         `json:"flyHz"`
	StrokeOffsetDeg float64         `json:"strokeOffsetDeg"`
	PlaneDeg        float64         `json:"planeDeg"`
	Samples         []vector        `json:"samples"`
	Geometry        json.RawMessage `json:"geometry"`
	Drive           calibration     `json:"drive"`
}

// Chord and span orient the root. Flex adds displacement along their cross
// product at grid nodes, in 0.1 µm. The robot reference supplies angles alone.
type frame struct {
	Angles vector  `json:"angles"`
	Chord  vector  `json:"chord"`
	Span   vector  `json:"span"`
	Load   *load   `json:"load,omitempty"`
	Flex   []int32 `json:"flex,omitempty"`
}

type replay struct {
	File     string          `json:"file"`
	Beat     int             `json:"beat"`
	Beats    int             `json:"beats"`
	FlyHz    float64         `json:"flyHz"`
	Frames   []frame         `json:"frames"`
	Geometry json.RawMessage `json:"geometry"`
	Neural   neuralBeat      `json:"neural"`
}

func pose(raw vector, offsetDeg, planeDeg float64) frame {
	angles := vector{-raw[0] + offsetDeg, raw[1], -raw[2]}
	return oriented(angles, planeDeg)
}

func oriented(angles vector, planeDeg float64) frame {
	const radians = math.Pi / 180
	sp, cp := math.Sincos(angles[0] * radians)
	st, ct := math.Sincos(-angles[1] * radians)
	se, ce := math.Sincos(angles[2] * radians)
	sb, cb := math.Sincos(planeDeg * radians)

	// Active rotations from the wing to the body: Ry(plane) Rx(phi) Rz(-theta) Ry(eta).
	transform := func(x, y float64) vector {
		x, z := ce*x, -se*x
		x, y = ct*x-st*y, st*x+ct*y
		y, z = cp*y-sp*z, sp*y+cp*z
		return vector{cb*x + sb*z, y, -sb*x + cb*z}
	}
	return frame{Angles: angles, Chord: transform(1, 0), Span: transform(0, 1)}
}

func loadReplay(beat int, rho float64) (replay, error) {
	var c capture
	if err := json.Unmarshal(recording, &c); err != nil {
		return replay{}, err
	}
	if len(c.Samples) < 2 || c.FlyHz <= 0 {
		return replay{}, fmt.Errorf("incomplete source recording")
	}
	frames := make([]frame, len(c.Samples))
	for i, row := range c.Samples {
		frames[i] = pose(row, c.StrokeOffsetDeg, c.PlaneDeg)
	}
	neural, err := simulate(c, beat, 10, rho, true)
	return replay{c.File, c.Beat, c.Beats, c.FlyHz, frames, c.Geometry, neural}, err
}

func renderPage(beat int, rho float64) ([]byte, error) {
	js, err := os.ReadFile("build/app.js")
	if err != nil {
		return nil, fmt.Errorf("build the viewer with npm ci and npm run web: %w", err)
	}
	data, err := loadReplay(beat, rho)
	if err != nil {
		return nil, err
	}
	payload, err := json.Marshal(data)
	if err != nil {
		return nil, err
	}
	// The inert markers occur once in our local shell. json.Marshal escapes
	// HTML delimiters; esbuild also escapes inline script terminators.
	page := strings.NewReplacer("/*VIEWER_STYLE*/", style, "/*REPLAY_JSON*/", string(payload),
		"/*VIEWER_SCRIPT*/", string(js), "/*NOTICES*/", notices).Replace(shell)
	return []byte(page), nil
}

func main() {
	export := flag.String("export", "", "write an offline HTML replay to this path")
	address := flag.String("listen", "127.0.0.1:8073", "local viewer address")
	beat := flag.Int("beat", 100, "motor-driven beat, 0..199 from neural time 2.000 s")
	rho := flag.Float64("air-density", standardAir, "operating air density in kg/m³ (torque calibration uses 1.225)")
	flag.Parse()
	page, err := renderPage(*beat, *rho)
	if err != nil {
		log.Fatal(err)
	}
	if *export != "" {
		if err := os.WriteFile(*export, page, 0644); err != nil {
			log.Fatal(err)
		}
		return
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		http.ServeContent(w, r, "wingbeat.html", time.Time{}, bytes.NewReader(page))
	})
	server := &http.Server{Addr: *address, Handler: mux, ReadHeaderTimeout: 5 * time.Second}
	log.Printf("Wingbeat Lab at http://%s", *address)
	log.Fatal(server.ListenAndServe())
}
