"""Every picture as a dot: where the model puts it, and which five are closest."""
import streamlit as st

import common
import retrieval
import scene3d
from src import masks

st.title("3D code map")
st.markdown("Each dot is one catalogue picture, placed by its code and coloured by kind. Pictures with similar "
            "codes sit close together, **although the model was never told the kinds**. The white dot is your "
            "picture, and the white lines lead to its five closest items.")

chosen = common.decision() or "vae_z16_b1"
spec = (int(chosen.split("_")[1][1:]), float(chosen.split("_")[2][1:]), st.session_state["seed"])
common.model(*spec)  # stops with a message if this model has not been trained
catalog = common.data_now()["train"]
i = st.session_state["image"]
query = common.image_tensor(i)

if st.toggle("Hide the middle of my picture", key="map_hide", help="Watch where the white dot moves."):
    query = masks.apply_mask(query, masks.load_mask_spec())

data = scene3d.map_data(retrieval.index("vae", spec, common.mode()), retrieval.feature_fn("vae", spec)(query),
                        catalog["ids"], catalog["x"], catalog["y"], common.CLASSES)
rows, _ = retrieval.five_closest("vae", spec, query)
cells = common.row(vertical_alignment="bottom")
with cells.container(width=112):
    common.picture(query, f"You: {common.CLASSES[common.label(i)]}", size=112)
for row in rows.tolist():
    with cells.container(width=84):
        common.picture(catalog["x"][row], common.CLASSES[int(catalog["y"][row])], size=84)
scene3d.code_map(data)
st.caption(f"3D is a shadow of {spec[0]} numbers: these three directions keep {data['kept']:.0%} of the variation. "
           f"The five closest are chosen using all {spec[0]}, so a line can look longer than you expect.")
