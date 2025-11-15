# Quick Start Guide

Get started with the LLM Post-Training & RL learning platform in minutes!

## Installation

```bash
# Clone the repository (if not already done)
cd llm-and-rl-journey

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Launch the Interactive Platform

```bash
streamlit run streamlit_app.py
```

This will open the interactive learning platform in your browser at `http://localhost:8501`.

## Learning Paths

### Path 1: Beginner (New to LLM Post-Training)

1. **Introduction** - Understand the landscape
2. **Supervised Fine-Tuning** - The foundation
3. **DPO** - Simplest modern approach
4. **Tricks & Debugging** - Practical wisdom

**Time**: 1-2 weeks

### Path 2: Intermediate (Some ML Experience)

1. **Introduction**
2. **SFT**
3. **Reward Modeling**
4. **RLHF & PPO**
5. **DPO**
6. **Advanced Techniques**

**Time**: 3-4 weeks

### Path 3: Advanced (Research Focus)

Complete all guides sequentially + implement algorithms from scratch

**Time**: 6-8 weeks

## Code Examples

All code examples are in the `code/` directory:

- `sft_trainer.py` - Supervised fine-tuning
- `reward_model.py` - Reward model training
- `dpo_trainer.py` - DPO implementation
- `grpo_trainer.py` - GRPO implementation

### Running Examples

```bash
# Install dependencies first
pip install -r requirements.txt

# Run SFT example
python code/sft_trainer.py

# Run DPO example
python code/dpo_trainer.py

# Run GRPO example
python code/grpo_trainer.py
```

**Note**: These are educational implementations. For production, use libraries like `trl` or `OpenRLHF`.

## Project Structure

```
llm-and-rl-journey/
├── README.md              # Main overview
├── QUICKSTART.md          # This file
├── requirements.txt       # Dependencies
├── streamlit_app.py       # Interactive UI
├── docs/                  # All learning materials
│   ├── 01_introduction.md
│   ├── 02_supervised_finetuning.md
│   ├── 03_reward_modeling.md
│   ├── 04_rlhf.md
│   ├── 05_ppo.md
│   ├── 06_dpo.md
│   ├── 07_grpo.md
│   ├── 08_rlvr.md
│   ├── 09_advanced_techniques.md
│   ├── 10_tricks_debugging.md
│   ├── 11_research_frontiers.md
│   └── resources.md
└── code/                  # Python implementations
    ├── sft_trainer.py
    ├── reward_model.py
    ├── dpo_trainer.py
    └── grpo_trainer.py
```

## Key Features

### In Each Guide

- ✅ **Tricks**: Practical tips that make things work
- 🧠 **Intuitions**: Deep conceptual understanding
- ⚠️ **Pitfalls**: Common mistakes to avoid
- 📊 **Empirical Findings**: What actually works in practice

### Code Implementations

- Clear, documented code
- Educational focus (not production-ready)
- Implements key concepts from guides
- Runnable examples

## Recommended Workflow

1. **Read** the markdown guide for a topic
2. **Review** the corresponding code example
3. **Experiment** - modify the code, try different hyperparameters
4. **Apply** - implement on your own dataset/problem

## Getting Help

### Within the Guide

- Each topic has extensive troubleshooting
- See "Tricks & Debugging" for common issues
- "Pitfalls" sections in each guide

### External Resources

- See `docs/resources.md` for papers, courses, communities
- Join Hugging Face Discord for questions
- Follow researchers on Twitter/X for latest updates

## Next Steps

### After Completing the Guide

1. **Implement a project**:
   - Fine-tune a model for your domain
   - Build a reward model
   - Experiment with DPO vs. RLHF

2. **Contribute to open source**:
   - Hugging Face TRL
   - OpenRLHF
   - Share your learnings

3. **Stay updated**:
   - Follow latest research (arXiv)
   - Join communities
   - Experiment with new techniques

## Tips for Success

1. **Follow sequentially** - Each topic builds on previous ones
2. **Don't skip SFT** - It's the foundation for everything
3. **Prioritize data quality** over algorithm complexity
4. **Experiment hands-on** - Reading alone isn't enough
5. **Join communities** - Learn from practitioners

## Common Questions

### Q: Do I need a GPU?

**A**: For learning, you can use small models (GPT-2, Pythia-160M) on CPU. For practical applications, GPU is highly recommended.

### Q: Which algorithm should I use?

**A**: Start with SFT. If you need alignment, try DPO first (simpler than RLHF). Only use RLHF if you have complex rewards.

### Q: How much data do I need?

**A**:
- **SFT**: 1K-10K high-quality examples
- **Reward modeling**: 10K-50K preferences
- **RLHF/DPO**: Same as reward modeling

Quality > quantity!

### Q: Can I use this for commercial projects?

**A**: The guide and code are MIT licensed. However, check licenses of models and libraries you use.

### Q: How long does training take?

**A**:
- **SFT**: Hours to days (depends on model size)
- **Reward modeling**: Hours
- **DPO**: Hours to days
- **RLHF**: Days to weeks (more expensive)

## Troubleshooting

### Streamlit won't start

```bash
# Make sure streamlit is installed
pip install streamlit

# Try specifying port
streamlit run streamlit_app.py --server.port 8502
```

### Import errors

```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade
```

### Out of memory

- Use smaller batch size
- Use gradient accumulation
- Use LoRA instead of full fine-tuning
- Try smaller model

## Support

This is a community learning resource. For issues or improvements:

1. Check the docs/resources.md for papers and references
2. See Tricks & Debugging guide for common problems
3. Consult Hugging Face forums or Discord

---

**Ready to start?** Launch the Streamlit app and begin with the Introduction!

```bash
streamlit run streamlit_app.py
```

Happy learning! 🚀
