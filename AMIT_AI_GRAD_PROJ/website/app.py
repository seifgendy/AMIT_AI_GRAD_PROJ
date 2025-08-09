import streamlit as st
from inference_sdk import InferenceHTTPClient
import tempfile

# Roboflow client setup
client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="9pfRH5Wloe39DPbX1O2k"
)

st.title("🧠 Roboflow Property Extractor")
st.write("Upload an image to get the property_definition from your workflow.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_path = tmp_file.name

    try:
        result = client.run_workflow(
            workspace_name="gendy-zoo",
            workflow_id="detect-and-classify",
            images={"image": temp_path},
            use_cache=True
        )

        # Parse the property_definition values
        values = []
        for item in result:
            prop_def = item.get("property_definition", [])
            for inner_list in prop_def:
                values.extend(inner_list)

        if values:
            st.subheader("📌 Extracted property_definition:")
            for val in values:
                st.success(val)
        else:
            st.warning("No values found in property_definition.")

    except Exception as e:
        st.error(f"❌ Error during inference:\n{e}")
