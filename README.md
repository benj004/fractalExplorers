# Fractals, Dynamical Systems, and Computational Exploration

This project is a **computational exploration lab** for fractals, dynamical systems, and generative mathematics.  
It is designed to support both:

- **Standalone scripts** (run once, generate images, interactive viewers), and  
- **Jupyter notebooks** (slow exploration, parameter tweaking, intuition-building).

The core idea is to **play with mathematical rules and see what patterns emerge**, in the spirit of:
- escape-time fractals (Mandelbrot / Julia),
- rule-space exploration (Wolfram-style computational universes),
- basin fractals from numerical methods (Newton / Halley).

---

## Project Structure

```text
fractal-project/
├── fractal_env/                  # Python virtual environment
├── requirements.txt
├── fractal_zoom_studio.py         # Option 1: Mandelbrot / Julia interactive viewer
├── fractal_rule_search.py         # Option 2: rule/parameter search for fractals
├── newton_halley_fractals.py      # Option 3: Newton / Halley basin fractals
├── notebooks/
│   ├── mandelbrot_experiments.ipynb
│   ├── rule_search_playground.ipynb
│   └── basin_fractals.ipynb
└── outputs/
