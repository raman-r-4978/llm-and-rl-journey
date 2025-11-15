# Resources for LLM Post-Training & RL

Curated collection of papers, courses, codebases, and communities.

## 📄 Essential Papers

### RLHF Foundations

1. **"Training language models to follow instructions with human feedback"** (OpenAI, 2022)
   - InstructGPT / ChatGPT foundation
   - [arXiv](https://arxiv.org/abs/2203.02155)

2. **"Learning to summarize from human feedback"** (OpenAI, 2020)
   - First major RLHF success
   - [arXiv](https://arxiv.org/abs/2009.01325)

3. **"Fine-Tuning Language Models from Human Preferences"** (OpenAI, 2019)
   - Early RLHF work
   - [arXiv](https://arxiv.org/abs/1909.08593)

### RL Algorithms

4. **"Proximal Policy Optimization Algorithms"** (Schulman et al., 2017)
   - PPO algorithm
   - [arXiv](https://arxiv.org/abs/1707.06347)

5. **"Trust Region Policy Optimization"** (Schulman et al., 2015)
   - TRPO, precursor to PPO
   - [arXiv](https://arxiv.org/abs/1502.05477)

6. **"High-Dimensional Continuous Control Using Generalized Advantage Estimation"** (Schulman et al., 2016)
   - GAE for advantage estimation
   - [arXiv](https://arxiv.org/abs/1506.02438)

### DPO and Variants

7. **"Direct Preference Optimization: Your Language Model is Secretly a Reward Model"** (Stanford, 2023)
   - DPO algorithm
   - [arXiv](https://arxiv.org/abs/2305.18290)

8. **"KTO: Model Alignment as Prospect Theoretic Optimization"** (2024)
   - Binary feedback instead of preferences
   - [arXiv](https://arxiv.org/abs/2402.01306)

9. **"Statistical Rejection Sampling Improves Preference Optimization"** (2023)
   - RSO algorithm
   - [arXiv](https://arxiv.org/abs/2309.06657)

### Safety and Alignment

10. **"Constitutional AI: Harmlessness from AI Feedback"** (Anthropic, 2022)
    - RLAIF, self-improvement
    - [arXiv](https://arxiv.org/abs/2212.08073)

11. **"Red Teaming Language Models to Reduce Harms"** (Anthropic, 2022)
    - Adversarial testing
    - [arXiv](https://arxiv.org/abs/2209.07858)

12. **"Scaling Laws for Reward Model Overoptimization"** (Anthropic, 2022)
    - Analyzes reward hacking
    - [arXiv](https://arxiv.org/abs/2210.10760)

### Reward Modeling

13. **"Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback"** (Anthropic, 2022)
    - Detailed RLHF pipeline
    - [arXiv](https://arxiv.org/abs/2204.05862)

14. **"Open Problems in Cooperative AI"** (DeepMind, 2020)
    - Multi-agent alignment
    - [arXiv](https://arxiv.org/abs/2012.08630)

### Process Supervision

15. **"Let's Verify Step by Step"** (OpenAI, 2023)
    - Process reward models for math
    - [arXiv](https://arxiv.org/abs/2305.20050)

16. **"Solving Math Word Problems with Process- and Outcome-based Feedback"** (2023)
    - RLVR techniques
    - [arXiv](https://arxiv.org/abs/2211.14275)

### Evaluation

17. **"Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena"** (2023)
    - Evaluation benchmarks
    - [arXiv](https://arxiv.org/abs/2306.05685)

18. **"AlpacaEval: An Automatic Evaluator of Instruction-following Models"** (2023)
    - Automated evaluation
    - [GitHub](https://github.com/tatsu-lab/alpaca_eval)

---

## 🎓 Courses and Tutorials

### Online Courses

1. **Deep Reinforcement Learning (UC Berkeley CS285)**
   - Sergey Levine
   - [Website](http://rail.eecs.berkeley.edu/deeprlcourse/)
   - Excellent RL foundations

2. **Hugging Face Deep RL Course**
   - Free, hands-on
   - [Website](https://huggingface.co/learn/deep-rl-course)
   - Practical implementations

3. **Spinning Up in Deep RL (OpenAI)**
   - Josh Achiam
   - [Website](https://spinningup.openai.com/)
   - Code + theory

4. **Stanford CS224N: Natural Language Processing**
   - Christopher Manning
   - [Website](http://web.stanford.edu/class/cs224n/)
   - LLM fundamentals

5. **Stanford CS324: Large Language Models**
   - Percy Liang, Tatsu Hashimoto
   - [Website](https://stanford-cs324.github.io/winter2022/)
   - LLM-specific, covers RLHF

### YouTube Playlists

6. **Yannic Kilcher's RLHF Videos**
   - Paper explanations
   - [Channel](https://www.youtube.com/@YannicKilcher)

7. **Aleksa Gordić's ML Papers**
   - Deep dives into papers
   - [Channel](https://www.youtube.com/@TheAIEpiphany)

### Tutorials and Blogs

8. **Hugging Face RLHF Blog**
   - [Blog](https://huggingface.co/blog/rlhf)
   - Comprehensive overview

9. **OpenAI's RLHF Blog Posts**
   - [InstructGPT](https://openai.com/research/instruction-following)
   - [ChatGPT](https://openai.com/blog/chatgpt)

10. **Anthropic's Constitutional AI Blog**
    - [Blog](https://www.anthropic.com/index/constitutional-ai-harmlessness-from-ai-feedback)

---

## 💻 Open Source Codebases

### RLHF Implementations

1. **Hugging Face TRL (Transformer Reinforcement Learning)**
   - [GitHub](https://github.com/huggingface/trl)
   - PPO, DPO, reward modeling
   - Production-ready

2. **OpenRLHF**
   - [GitHub](https://github.com/OpenRLHF/OpenRLHF)
   - Full RLHF pipeline
   - Ray-based distributed training

3. **DeepSpeed-Chat**
   - [GitHub](https://github.com/microsoft/DeepSpeedExamples/tree/master/applications/DeepSpeed-Chat)
   - Microsoft's RLHF system
   - Efficient, scalable

4. **RL4LMs**
   - [GitHub](https://github.com/allenai/RL4LMs)
   - Allen AI's RL for language models
   - Multiple algorithms

### DPO Implementations

5. **TRL DPO Trainer**
   - [Docs](https://huggingface.co/docs/trl/dpo_trainer)
   - Easy-to-use DPO

6. **Stanford Alpaca**
   - [GitHub](https://github.com/tatsu-lab/stanford_alpaca)
   - SFT baseline

### Reward Modeling

7. **reward-modeling**
   - [GitHub](https://github.com/anthropics/hh-rlhf)
   - Anthropic's preference data & reward models

8. **OpenAssistant**
   - [GitHub](https://github.com/LAION-AI/Open-Assistant)
   - Open-source assistant with RLHF

### Fine-Tuning Libraries

9. **LLaMA-Factory**
   - [GitHub](https://github.com/hiyouga/LLaMA-Factory)
   - Unified fine-tuning (SFT, DPO, PPO)
   - Supports many models

10. **Axolotl**
    - [GitHub](https://github.com/OpenAccess-AI-Collective/axolotl)
    - Fine-tuning toolkit
    - Config-based

### Utilities

11. **PEFT (Parameter-Efficient Fine-Tuning)**
    - [GitHub](https://github.com/huggingface/peft)
    - LoRA, prefix tuning, adapters

12. **bitsandbytes**
    - [GitHub](https://github.com/TimDettmers/bitsandbytes)
    - Quantization (int8, int4)

---

## 📚 Books

1. **"Reinforcement Learning: An Introduction"** (Sutton & Barto, 2018)
   - RL bible
   - [Free PDF](http://incompleteideas.net/book/the-book.html)

2. **"Deep Reinforcement Learning Hands-On"** (Maxim Lapan, 2020)
   - Practical implementations
   - PyTorch-based

3. **"Algorithms for Reinforcement Learning"** (Csaba Szepesvári, 2010)
   - Concise theory
   - [Free PDF](https://sites.ualberta.ca/~szepesva/papers/RLAlgsInMDPs.pdf)

---

## 🗂️ Datasets

### Preference Datasets

1. **Anthropic HH-RLHF**
   - [Hugging Face](https://huggingface.co/datasets/Anthropic/hh-rlhf)
   - Helpful & harmless preferences
   - 170K comparisons

2. **OpenAssistant Conversations**
   - [Hugging Face](https://huggingface.co/datasets/OpenAssistant/oasst1)
   - Multilingual conversations
   - Tree-structured

3. **UltraFeedback**
   - [Hugging Face](https://huggingface.co/datasets/openbmb/UltraFeedback)
   - High-quality preferences
   - 64K prompts

### Instruction Datasets

4. **Alpaca**
   - [GitHub](https://github.com/tatsu-lab/stanford_alpaca)
   - 52K instruction-following examples

5. **Dolly**
   - [Hugging Face](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
   - 15K human-generated

6. **FLAN**
   - [GitHub](https://github.com/google-research/FLAN)
   - Multi-task instruction tuning
   - 1,800+ tasks

### Evaluation Datasets

7. **MT-Bench**
   - [GitHub](https://github.com/lm-sys/FastChat/tree/main/fastchat/llm_judge)
   - Multi-turn conversations
   - 80 high-quality prompts

8. **AlpacaEval**
   - [GitHub](https://github.com/tatsu-lab/alpaca_eval)
   - 805 prompts
   - Automated evaluation

---

## 🌐 Communities and Forums

### Discord

1. **Hugging Face Discord**
   - Active community
   - [Invite](https://discord.gg/hugging-face)

2. **EleutherAI Discord**
   - Research-focused
   - [Invite](https://discord.gg/eleutherai)

### Reddit

3. **r/MachineLearning**
   - Papers, discussions
   - [Subreddit](https://reddit.com/r/MachineLearning)

4. **r/LocalLLaMA**
   - Open-source LLMs
   - [Subreddit](https://reddit.com/r/LocalLLaMA)

### Twitter/X

5. **#RLHF hashtag**
   - Latest research
   - Follow researchers

### Forums

6. **AI Alignment Forum**
   - Safety-focused
   - [Website](https://alignmentforum.org)

7. **LessWrong**
   - Rationality, AI safety
   - [Website](https://lesswrong.com)

---

## 🔧 Tools

### Training Frameworks

1. **PyTorch**
   - [Website](https://pytorch.org)
   - Standard for research

2. **DeepSpeed**
   - [GitHub](https://github.com/microsoft/DeepSpeed)
   - Efficient distributed training

3. **Accelerate**
   - [GitHub](https://github.com/huggingface/accelerate)
   - Multi-GPU made easy

### Experiment Tracking

4. **Weights & Biases**
   - [Website](https://wandb.ai)
   - Logging, visualization

5. **TensorBoard**
   - [Website](https://tensorflow.org/tensorboard)
   - Free, local tracking

### Model Hosting

6. **Hugging Face Hub**
   - [Website](https://huggingface.co)
   - Model sharing

7. **Replicate**
   - [Website](https://replicate.com)
   - Easy deployment

---

## 📊 Benchmarks and Leaderboards

1. **Chatbot Arena**
   - [Website](https://chat.lmsys.org)
   - Human-preference ELO rankings

2. **Open LLM Leaderboard**
   - [Hugging Face](https://huggingface.co/spaces/HuggingFaceH4/open_llm_leaderboard)
   - Academic benchmarks

3. **AlpacaEval Leaderboard**
   - [Website](https://tatsu-lab.github.io/alpaca_eval/)
   - Instruction-following

4. **MT-Bench**
   - [GitHub](https://github.com/lm-sys/FastChat/tree/main/fastchat/llm_judge)
   - Multi-turn quality

---

## 🎤 Podcasts

1. **The Inside View**
   - Michael I. Jordan
   - ML theory and practice

2. **AXRP (AI X-Risk Research Podcast)**
   - Daniel Filan
   - AI safety research

3. **Machine Learning Street Talk**
   - Deep technical discussions
   - [YouTube](https://www.youtube.com/@MachineLearningStreetTalk)

4. **The Gradient Podcast**
   - Interviews with researchers

---

## 📰 Newsletters

1. **Import AI** (Jack Clark)
   - Weekly AI news
   - [Subscribe](https://jack-clark.net)

2. **The Batch** (DeepLearning.AI)
   - Weekly ML updates
   - [Subscribe](https://www.deeplearning.ai/the-batch/)

3. **TLDR AI**
   - Daily AI news
   - [Subscribe](https://tldr.tech/ai)

4. **Hugging Face Newsletter**
   - [Subscribe](https://huggingface.co/subscribe/newsletter)

---

## 🎯 Next Steps

### For Beginners

1. Take Hugging Face Deep RL Course
2. Read InstructGPT paper
3. Implement SFT with TRL
4. Fine-tune a small model (GPT-2, Pythia)

### For Intermediate

1. Implement DPO from scratch
2. Train a reward model
3. Run PPO on a 7B model
4. Contribute to open-source (TRL, OpenRLHF)

### For Advanced

1. Reproduce a recent paper (DPO, SPIN, etc.)
2. Experiment with multi-objective optimization
3. Build a custom reward model
4. Publish your findings

---

## 📝 Citation

If you use ideas or code from this guide, please cite:

```bibtex
@misc{llm-posttraining-guide,
  title={LLM Post-Training and RL Mastery Guide},
  author={[Your Name]},
  year={2024},
  url={https://github.com/[your-repo]}
}
```

---

## 🤝 Contributing

This is a living resource. If you find useful papers, tools, or resources, please contribute!

**How to contribute**:
1. Fork the repository
2. Add your resources
3. Submit a pull request

---

**Happy learning!** 🚀📚
