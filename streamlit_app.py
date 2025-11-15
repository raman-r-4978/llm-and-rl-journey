"""
LLM Post-Training & RL Learning Platform

Interactive Streamlit app for navigating the learning materials.
"""

import streamlit as st
import os
from pathlib import Path


# Page config
st.set_page_config(
    page_title="LLM Post-Training Mastery",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .phase-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #ff7f0e;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .stMarkdown {
        text-align: justify;
    }
</style>
""", unsafe_allow_html=True)


# Document mapping
DOCS = {
    "Introduction": "docs/01_introduction.md",
    "Supervised Fine-Tuning (SFT)": "docs/02_supervised_finetuning.md",
    "Reward Modeling": "docs/03_reward_modeling.md",
    "RLHF & PPO": "docs/04_rlhf.md",
    "PPO Deep Dive": "docs/05_ppo.md",
    "DPO: Direct Preference Optimization": "docs/06_dpo.md",
    "GRPO: Group Relative Policy Optimization": "docs/07_grpo.md",
    "RLVR: RL with Verifiable Rewards": "docs/08_rlvr.md",
    "Advanced Techniques": "docs/09_advanced_techniques.md",
    "Tricks & Debugging": "docs/10_tricks_debugging.md",
    "Research Frontiers": "docs/11_research_frontiers.md",
    "Resources & References": "docs/resources.md"
}

# Phase organization
PHASES = {
    "Phase 1: Foundations": [
        "Introduction",
        "Supervised Fine-Tuning (SFT)",
        "Reward Modeling"
    ],
    "Phase 2: Core RL Techniques": [
        "RLHF & PPO",
        "PPO Deep Dive"
    ],
    "Phase 3: Modern Alternatives": [
        "DPO: Direct Preference Optimization",
        "GRPO: Group Relative Policy Optimization",
        "RLVR: RL with Verifiable Rewards"
    ],
    "Phase 4: Advanced Topics": [
        "Advanced Techniques",
        "Tricks & Debugging",
        "Research Frontiers"
    ],
    "📚 Reference": [
        "Resources & References"
    ]
}


def load_markdown(filepath: str) -> str:
    """Load markdown file content."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        return f"⚠️ File not found: {filepath}"


def render_sidebar():
    """Render sidebar navigation."""
    st.sidebar.title("📖 Learning Journey")

    # Progress tracker
    if 'completed_topics' not in st.session_state:
        st.session_state.completed_topics = set()

    # Navigation
    selected_topic = None

    for phase, topics in PHASES.items():
        st.sidebar.markdown(f"### {phase}")

        for topic in topics:
            # Check if completed
            is_completed = topic in st.session_state.completed_topics
            prefix = "✅ " if is_completed else "📄 "

            if st.sidebar.button(f"{prefix}{topic}", key=topic):
                selected_topic = topic

    # Quick actions
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎯 Quick Actions")

    if st.sidebar.button("🔄 Reset Progress"):
        st.session_state.completed_topics = set()
        st.rerun()

    if st.sidebar.button("📊 View Progress"):
        st.session_state.show_progress = True

    # Code examples
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 💻 Code Examples")

    code_files = {
        "SFT Trainer": "code/sft_trainer.py",
        "Reward Model": "code/reward_model.py",
        "DPO Trainer": "code/dpo_trainer.py",
        "GRPO Trainer": "code/grpo_trainer.py"
    }

    for name, filepath in code_files.items():
        if st.sidebar.button(name, key=f"code_{name}"):
            st.session_state.view_code = filepath

    return selected_topic


def render_main_content(selected_topic: str):
    """Render main content area."""
    if selected_topic:
        # Load and display markdown
        filepath = DOCS.get(selected_topic)

        if filepath:
            content = load_markdown(filepath)

            # Display topic title
            st.markdown(f'<div class="main-header">{selected_topic}</div>', unsafe_allow_html=True)

            # Display content
            st.markdown(content)

            # Mark as complete button
            col1, col2, col3 = st.columns([1, 1, 1])

            with col2:
                if selected_topic not in st.session_state.completed_topics:
                    if st.button("✅ Mark as Complete", key=f"complete_{selected_topic}"):
                        st.session_state.completed_topics.add(selected_topic)
                        st.success(f"Completed: {selected_topic}")
                        st.rerun()
                else:
                    st.success("✓ Completed!")

    elif 'view_code' in st.session_state:
        # Display code
        filepath = st.session_state.view_code

        st.markdown('<div class="main-header">📝 Code Example</div>', unsafe_allow_html=True)
        st.markdown(f"**File:** `{filepath}`")

        try:
            with open(filepath, 'r') as f:
                code = f.read()
            st.code(code, language='python', line_numbers=True)
        except FileNotFoundError:
            st.error(f"File not found: {filepath}")

        if st.button("← Back to Docs"):
            del st.session_state.view_code
            st.rerun()

    elif 'show_progress' in st.session_state and st.session_state.show_progress:
        # Display progress
        render_progress()

    else:
        # Welcome page
        render_welcome()


def render_welcome():
    """Render welcome page."""
    st.markdown('<div class="main-header">🚀 LLM Post-Training & RL Mastery</div>', unsafe_allow_html=True)

    st.markdown("""
    ## Welcome to Your Learning Journey!

    This comprehensive guide covers everything you need to master LLM post-training and reinforcement learning,
    from foundational concepts to cutting-edge techniques.

    ### 📚 What You'll Learn

    - **Supervised Fine-Tuning (SFT)**: The foundation of all post-training
    - **Reward Modeling**: Learning human preferences
    - **RLHF & PPO**: Traditional reinforcement learning approach
    - **DPO**: Modern, simpler alternative to RLHF
    - **GRPO & RLVR**: Cutting-edge techniques
    - **Advanced Methods**: Constitutional AI, multi-objective optimization, and more
    - **Practical Tricks**: Battle-tested insights from years of research

    ### 🎯 How to Use This Platform

    1. **Navigate** using the sidebar on the left
    2. **Follow the phases** sequentially for a structured learning path
    3. **Mark topics as complete** to track your progress
    4. **Explore code examples** to see implementations
    5. **Reference materials** anytime you need a refresher

    ### 💡 Key Features

    - ✅ **Tricks & Insights**: Practical tips at the end of each topic
    - 🧠 **Intuitions**: Deep conceptual understanding
    - ⚠️ **Pitfalls**: Common mistakes to avoid
    - 📊 **Empirical Findings**: What actually works in practice
    - 💻 **Code Examples**: Educational implementations

    ### 🚀 Get Started

    **Beginners**: Start with [Introduction](docs/01_introduction.md)

    **Experienced**: Jump to specific topics using the sidebar

    **Researchers**: Check out [Research Frontiers](docs/11_research_frontiers.md)

    ---

    ### 📖 Learning Path Overview
    """)

    # Display phases
    for phase, topics in PHASES.items():
        if phase != "📚 Reference":
            st.markdown(f'<div class="phase-header">{phase}</div>', unsafe_allow_html=True)

            for topic in topics:
                is_completed = topic in st.session_state.completed_topics
                status = "✅" if is_completed else "⬜"
                st.markdown(f"{status} **{topic}**")

    st.markdown("---")

    st.markdown("""
    ### 🤝 Who This Is For

    - ML Engineers moving into LLM post-training
    - Researchers wanting comprehensive coverage
    - Practitioners seeking battle-tested insights
    - Teams building RLHF/DPO systems

    ### 🛠️ Prerequisites

    - Strong Python programming
    - Deep learning fundamentals (PyTorch/JAX)
    - Basic understanding of transformers
    - Familiarity with language models

    ---

    **Ready to begin?** Select a topic from the sidebar or start with the Introduction!
    """)


def render_progress():
    """Render progress page."""
    st.markdown('<div class="main-header">📊 Your Progress</div>', unsafe_allow_html=True)

    total_topics = sum(len(topics) for phase, topics in PHASES.items() if phase != "📚 Reference")
    completed = len(st.session_state.completed_topics)

    # Progress bar
    progress = completed / total_topics if total_topics > 0 else 0
    st.progress(progress)

    st.markdown(f"""
    ### {completed} / {total_topics} Topics Completed ({progress * 100:.1f}%)
    """)

    # Phase breakdown
    for phase, topics in PHASES.items():
        if phase != "📚 Reference":
            completed_in_phase = sum(1 for topic in topics if topic in st.session_state.completed_topics)
            total_in_phase = len(topics)

            st.markdown(f"#### {phase}")
            st.markdown(f"**{completed_in_phase} / {total_in_phase} complete**")

            for topic in topics:
                is_completed = topic in st.session_state.completed_topics
                status = "✅" if is_completed else "⬜"
                st.markdown(f"{status} {topic}")

            st.markdown("---")

    if st.button("← Back to Home"):
        st.session_state.show_progress = False
        st.rerun()


def main():
    """Main app logic."""
    # Initialize session state
    if 'completed_topics' not in st.session_state:
        st.session_state.completed_topics = set()

    # Render sidebar and get selection
    selected_topic = render_sidebar()

    # Render main content
    render_main_content(selected_topic)


if __name__ == "__main__":
    main()
