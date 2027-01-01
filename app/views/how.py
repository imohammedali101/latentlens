"""Home: click any part of the VAE to learn what it does, with the maths and real numbers."""
import streamlit as st

import common
import diagram
import parts
import visuals

state = st.session_state
state.setdefault("part", "input")


def go(key):
    state["part"] = key


st.title("How the VAE works")
st.markdown("A VAE squeezes a picture into a few numbers and rebuilds it. "
            "**Click any box** to learn about it, or press **Next** to follow the whole path.")
common.words("code", "encoder", "decoder", "β", "KL")
diagram.vae_map(state["part"])

key = state["part"]
part, step = parts.BY_KEY[key], parts.ORDER.index(key)
back, where, forward = st.columns([1, 2, 1], vertical_alignment="center")
back.button("← Back", disabled=step == 0, width="stretch",
            on_click=go, args=(parts.ORDER[max(step - 1, 0)],))
where.progress((step + 1) / len(parts.ORDER), text=f"Step {step + 1} of {len(parts.ORDER)}: {part['title']}")
forward.button("Next →", disabled=step == len(parts.ORDER) - 1, type="primary", width="stretch",
               on_click=go, args=(parts.ORDER[min(step + 1, len(parts.ORDER) - 1)],))

st.divider()
text, live = st.container(key="explain").columns([1, 1], gap="large")
with text:
    st.markdown(f"<h2 style='color:{part['color']};margin-bottom:0'>{part['title']}</h2>",
                unsafe_allow_html=True)
    st.markdown(f"#### {part['one_line']}")
    st.markdown(part["plain"])
    common.formula(rf"\color{{{part['color']}}}{{{part['equation']}}}")
    if common.maths():
        st.markdown("**Reading the symbols**\n\n" + "\n".join(f"- ${s}$ : {m}" for s, m in part["symbols"]))
with live:
    st.markdown("#### See it with your image")
    st.caption("Change the image or model in the left sidebar.")
    model, x, traced = common.trace_now()
    visuals.SHOW[key](model, x, traced)

st.markdown("#### How it connects")
left, right = st.columns(2)
for column, heading, others, arrow in ((left, "Comes from", parts.sources(key), "← "),
                                       (right, "Goes to", parts.targets(key), "")):
    with column:
        st.markdown(f"**{heading}**")
        for other in others:
            end = "" if arrow else " →"
            st.button(f"{arrow}{parts.BY_KEY[other]['title']}{end}", key=f"link_{heading}_{other}",
                      on_click=go, args=(other,), width="stretch")
        if not others:
            st.caption("This is where it starts.")

with st.expander("Why is it done this way?"):
    st.markdown(part["why"])
if common.maths():
    if "derivation" in part:
        with st.expander("Derivation, step by step", expanded=False):
            for number, (words, maths) in enumerate(part["derivation"], 1):
                st.markdown(f"**{number}.** {words}")
                common.formula(maths)
    with st.expander("The code that does this"):
        for target in part["code"]:
            common.source(target)
    with st.expander("What an examiner might ask"):
        for question, answer in part["questions"]:
            st.markdown(f"**Q: {question}**\n\nA: {answer}")
