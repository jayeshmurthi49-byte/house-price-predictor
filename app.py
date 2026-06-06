import gradio as gr
import pickle
import numpy as np

with open('house_price_model.pkl', 'rb') as f:
    model = pickle.load(f)


# Load saved model
def predict_price(
        MedInc, HouseAge, AveRooms,
                  AveBedrms, Population, AveOccup,
                  Latitude, Longitude):
    
    features = np.array([[MedInc, HouseAge, AveRooms,
                          AveBedrms, Population, AveOccup,
                          Latitude, Longitude]]) 
    
    prediction = model.predict(features)[0]
    return f"Predicted House price : ${prediction * 100000:.2f}"


# Gradio Interface

demo = gr.Interface(
    fn=predict_price,
    inputs=[
        gr.Number(label="Median Income",value=3.0),
        gr.Number(label="House Age",value=20.0),
        gr.Number(label="Average Rooms",value=5.0),
        gr.Number(label="Average Bedrooms",value=1.0),
        gr.Number(label="Population",value=500.0),
        gr.Number(label="Average Occupancy",value=3.0),
        gr.Number(label="Latitude",value=34.0),
        gr.Number(label="Longitude",value=-118.0)

    ],
    outputs=gr.Text(label="Prediction"),
    title="House price Prediction",
    description="Enter house details to predict California house price."
)
demo.launch() 