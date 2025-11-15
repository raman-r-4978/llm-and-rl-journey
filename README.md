# LLM Post-Training & RL Mastery Guide

> A comprehensive learning journey from fundamentals to cutting-edge techniques in LLM post-training and reinforcement learning, curated for practitioners with deep learning experience.

## 🎯 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Launch the interactive learning platform
streamlit run streamlit_app.py
```

## 📚 Learning Path

This guide is structured as a progressive learning journey. Each topic builds on previous concepts.

### Phase 1: Foundations (Week 1-2)
**For those new to LLM post-training**

1. **[Introduction to LLM Post-Training](docs/01_introduction.md)**
   - Why post-training matters
   - The post-training landscape
   - Key challenges and paradigms

2. **[Supervised Fine-Tuning (SFT)](docs/02_supervised_finetuning.md)**
   - Data collection and curation
   - Training dynamics
   - Tricks: learning rates, data mixing, catastrophic forgetting

3. **[Reward Modeling](docs/03_reward_modeling.md)**
   - Preference data collection
   - Bradley-Terry models
   - Tricks: handling disagreement, calibration, OOD detection

### Phase 2: Core RL Techniques (Week 3-4)
**Building the RL foundation**

4. **[RLHF: Reinforcement Learning from Human Feedback](docs/04_rlhf.md)**
   - The RLHF pipeline
   - KL divergence constraints
   - Tricks: reference model caching, advantage normalization

5. **[PPO: Proximal Policy Optimization](docs/05_ppo.md)**
   - Policy gradient methods
   - Clipping and trust regions
   - Tricks: value function design, hyperparameter sensitivity

### Phase 3: Modern Alternatives (Week 5-6)
**Beyond traditional RLHF**

6. **[DPO: Direct Preference Optimization](docs/06_dpo.md)**
   - Eliminating the reward model
   - The implicit reward function
   - Tricks: beta temperature, reference model selection

7. **[GRPO: Group Relative Policy Optimization](docs/07_grpo.md)**
   - Group-based advantages
   - Variance reduction
   - Tricks: group size, sampling strategies

8. **[RLVR: Reinforcement Learning with Verifiable Rewards](docs/08_rlvr.md)**
   - Verifiable reward signals
   - Process vs outcome supervision
   - Tricks: verification model training, reward shaping

### Phase 4: Advanced Topics (Week 7-8)
**Cutting-edge techniques and practical wisdom**

9. **[Advanced Techniques](docs/09_advanced_techniques.md)**
   - Constitutional AI
   - Multi-objective optimization
   - Iterative refinement
   - Self-improvement loops

10. **[Tricks & Debugging](docs/10_tricks_debugging.md)**
    - Common failure modes
    - Debugging strategies
    - Production considerations
    - Scaling laws for post-training

11. **[Research Frontiers](docs/11_research_frontiers.md)**
    - Open problems
    - Emerging directions
    - Key papers and researchers to follow

## 🔬 Code Examples

All algorithms have reference implementations in the [`code/`](code/) directory:

- `code/sft_trainer.py` - Supervised fine-tuning
- `code/reward_model.py` - Reward model training
- `code/ppo_trainer.py` - PPO implementation
- `code/dpo_trainer.py` - DPO implementation
- `code/grpo_trainer.py` - GRPO implementation
- `code/rlvr_trainer.py` - RLVR implementation
- `code/utils/` - Shared utilities and helpers

## 💡 Key Insights Collection

Each guide includes:
- ✅ **Tricks**: Practical tips that make things work
- 🧠 **Intuitions**: Deep understanding from years of research
- ⚠️ **Pitfalls**: Common mistakes to avoid
- 📊 **Empirical Findings**: What actually works in practice

## 🎓 Who This Is For

- **ML Engineers** moving into LLM post-training
- **Researchers** wanting comprehensive coverage of modern techniques
- **Practitioners** seeking battle-tested insights
- **Teams** building RLHF/DPO systems in production

## 📖 How to Use This Guide

1. **Linear Path**: Follow the numbered sequence for complete coverage
2. **Topic Jump**: Use the Streamlit app to navigate to specific topics
3. **Code First**: Start with implementations in `code/` and refer to docs
4. **Reference**: Use as a handbook for specific techniques and tricks

## 🛠️ Prerequisites

- Strong Python programming skills
- Deep learning fundamentals (PyTorch/JAX)
- Basic understanding of transformers
- Familiarity with language models

## 📚 Complementary Resources

See [resources.md](docs/resources.md) for:
- Seminal papers
- Recommended courses
- Useful codebases
- Communities and forums

## 🤝 Contributing

This is a living document. Insights and tricks are continuously updated based on the latest research and practical experience.

## 📝 License

MIT License - Feel free to use for learning and reference.

---

**Ready to begin?** Start with the [Introduction](docs/01_introduction.md) or launch the Streamlit app for an interactive experience!