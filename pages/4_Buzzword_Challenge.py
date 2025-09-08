import streamlit as st
from utils import inject_pastel_theme_css, render_shimmer_loader_css, inject_flip_card_css, BUZZWORDS


st.set_page_config(page_title="AI Buzzword Challenge", page_icon="🃏", layout="wide")
inject_pastel_theme_css()
render_shimmer_loader_css()
inject_flip_card_css()

st.title("AI Buzzword Challenge 🃏")
st.caption("Flip the cards to see definitions and fun facts.")

difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Expert"], index=0)
cards = BUZZWORDS.get(difficulty, [])

st.markdown("<div class='card-grid'>", unsafe_allow_html=True)

for i, item in enumerate(cards):
    term = item["term"]
    definition = item["definition"]
    fun = item["fun_fact"]
    toggle_id = f"flip_{difficulty}_{i}"
    st.markdown(
        f"""
        <div class="flip-card">
            <input class="flip-toggle" id="{toggle_id}" type="checkbox" />
            <label for="{toggle_id}">
                <div class="flip-inner">
                    <div class="flip-front">
                        {term}
                    </div>
                    <div class="flip-back">
                        <b>Definition:</b><br>{definition}<br><br>
                        <b>Fun fact:</b><br>{fun}
                    </div>
                </div>
            </label>
            <div class="flip-hint">Click to flip</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("</div>", unsafe_allow_html=True)


