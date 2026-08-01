
import joblib
import numpy as np
import gradio as gr
 
model = joblib.load("/app/model/california_housing_rf.joblib")
 
def predict(MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude):
    X = np.array([[MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude]])
    pred = model.predict(X)[0]
    return f"${pred*100000:,.0f}"
 
demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Median Income (10k$)", value=5.0),
        gr.Number(label="House Age", value=25),
        gr.Number(label="Average Rooms", value=6),
        gr.Number(label="Average Bedrooms", value=1),
        gr.Number(label="Population", value=1000),
        gr.Number(label="Average Occupancy", value=3),
        gr.Number(label="Latitude", value=34.05),
        gr.Number(label="Longitude", value=-118.24),
    ],
    outputs=gr.Textbox(label="Predicted House Value"),
    title="California Housing Price Predictor",
    description="Random Forest model trained on the 1990 California Census dataset.",
)
 
demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
 