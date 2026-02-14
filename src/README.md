# HGSADC-BRKGA-TTP

Hybrid Genetic Search with Adaptive Decoder and BRKGA for the Traveling Thief Problem

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Update Paths in main.py
```python

INSTANCE_ROOT = "your/instances/city100"
BKS_CSV = "your/bks_instances.csv"
OUTPUT_DIR = "results"
```

### 3. Run
```bash
python main.py
```

## Files Overview

**6 Files Total:**

1. **config_and_data.py** - Configuration parameters + Data structures (Config, Individual, TTPInstance)
2. **operators.py** - BiasVector, PackingDecoder, TTPEvaluator, TourOperators
3. **algorithm.py** - Main HGSADC-BRKGA algorithm
4. **utils.py** - File I/O, BKS lookup, Solution export, Validation
5. **main.py** - Run this to execute experiments
6. **requirements.txt** - Python dependencies

## Output Files

After running, you get:

1. **CSV Summary**: `results/results_TIMESTAMP.csv`
   - Objective values, BKS, gaps, runtime

2. **Detailed Solutions**: `results/solutions/INSTANCE_TIMESTAMP.txt`
   - Complete tour sequence
   - Full packing plan (items by city)
   - BRKGA random keys
   - All quality metrics
