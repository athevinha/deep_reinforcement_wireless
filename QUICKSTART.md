# Quick Start Guide

## 🚀 Getting Started in 3 Steps

### Step 1: Install Dependencies

#### Option A: Using Conda (Recommended)
```bash
# Create environment
conda create -n tf-drl tensorflow=2.9.1 python=3.9 keras=2.9 numpy=1.22.4

# Activate environment
conda activate tf-drl

# Install remaining packages
pip install scipy matplotlib
```

#### Option B: Using pip
```bash
# Create virtual environment (optional)
python -m venv venv
source venv/bin/activate  # macOS/Linux

# Install all dependencies
pip install -r requirements.txt
```

### Step 2: Test Installation

```bash
python test_installation.py
```

You should see all tests passing:
```
TEST SUMMARY
======================================================================
  Package Imports:          PASSED ✓
  Environment:              PASSED ✓
  Q-Learning Agent:         PASSED ✓
  Deep Q-Learning Agent:    PASSED ✓
  Quick Training:           PASSED ✓
======================================================================
Total: 5/5 tests passed
```

### Step 3: Run Training

#### Quick Demo (Fast, for testing)
```bash
# Edit parameters.py and set:
# T = 10000  # Quick test with 10K iterations

python q_learning_agent.py        # ~1 minute
# or
python deep_q_learning_agent.py   # ~2-3 minutes
```

#### Full Training (Recommended)
```bash
# Use default parameters.py settings:
# T = 1000000  # Full training

python q_learning_agent.py        # ~10-15 minutes
# or
python deep_q_learning_agent.py   # ~30-60 minutes (faster with GPU)
```

## 📊 Expected Output

### Q-Learning Training
```
Starting Q-Learning Training...
Total iterations: 1000000
----------------------------------------------------------
Iteration    1000 | Avg Reward: 1.2340 | Epsilon: 0.3678
Iteration    2000 | Avg Reward: 1.5670 | Epsilon: 0.1353
...
Iteration 1000000 | Avg Reward: 2.7845 | Epsilon: 0.0100
----------------------------------------------------------
Training completed! Final average reward: 2.7845
```

### Deep Q-Learning Training
```
Starting Deep Q-Learning Training...
Total iterations: 1000000
Batch size: 32
----------------------------------------------------------
Iteration    1000 | Avg Reward: 1.4560 | Epsilon: 0.3678
  -> Target network updated at iteration 5000
Iteration   10000 | Avg Reward: 2.1230 | Epsilon: 0.1353
...
Iteration 1000000 | Avg Reward: 3.1567 | Epsilon: 0.0100
----------------------------------------------------------
Training completed! Final average reward: 3.1567
```

## 🎯 Command Reference

| Command | Description | Time | Output |
|---------|-------------|------|--------|
| `python test_installation.py` | Test setup | <1 min | Test results |
| `python q_learning_agent.py` | Train Q-learning | ~15 min | q_table.pkl |
| `python deep_q_learning_agent.py` | Train DQN | ~60 min | dqn_model.keras |
| `python compare_agents.py` | Compare both | ~30 min | training_comparison.png |

## 🔧 Quick Configuration

Edit `parameters.py` for quick tests:

```python
# Quick test (10K iterations, ~1-2 minutes)
T = 10000
step = 500

# Medium test (100K iterations, ~5-10 minutes)
T = 100000
step = 1000

# Full training (1M iterations, ~15-60 minutes)
T = 1000000  # Default
step = 1000
```

## 📈 Visualization

After running `compare_agents.py`, you'll get:

- `training_comparison.png`: Learning curves for both algorithms
- Performance metrics printed to console
- Saved models for both agents

## 💡 Tips

1. **Speed up training**: Use GPU if available
2. **Quick testing**: Reduce `T` to 10,000 for fast validation
3. **Better results**: Increase `T` to 5,000,000 for convergence
4. **Memory issues**: Reduce `memory_size` or `batch_size` in `parameters.py`

## ❓ Troubleshooting

**Test fails?**
```bash
pip install --upgrade tensorflow keras numpy scipy
```

**Too slow?**
```python
# In parameters.py, reduce:
T = 50000  # Instead of 1000000
```

**Out of memory?**
```python
# In parameters.py, reduce:
memory_size = 5000  # Instead of 10000
batch_size = 16     # Instead of 32
```

## 📚 Next Steps

1. ✅ Run `test_installation.py`
2. ✅ Train Q-learning agent
3. ✅ Train Deep Q-learning agent
4. ✅ Compare both algorithms
5. 🎨 Modify `parameters.py` and experiment
6. 📖 Read full `README.md` for details

**Need help?** Check the full README.md or open an issue on GitHub.

---
*Ready to go? Run: `python test_installation.py`*
