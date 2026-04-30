import torch
from torchvision import transforms
from collections import Counter
from model_loader import get_model, get_class_names, get_device

# ----------------------
# Load Model
# ----------------------
model = get_model()
class_names = get_class_names()
device = get_device()

# ----------------------
# Image Transform
# ----------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ----------------------
# Scientific Names
# ----------------------
scientific_names = {
    "Tomato": "Solanum lycopersicum",
    "Potato": "Solanum tuberosum",
    "Pepper": "Capsicum annuum"
}

# ----------------------
# Potato Allowed Diseases
# ----------------------
potato_diseases = ["Early_blight", "Late_blight", "healthy"]

# ----------------------
# Remedies
# ----------------------
remedies = {

# POTATO
"Potato___Early_blight": [
"Spray Mancozeb fungicide (2 g/L).",
"Remove infected leaves.",
"Practice crop rotation."
],

"Potato___Late_blight": [
"Apply Metalaxyl + Mancozeb fungicide.",
"Avoid overhead irrigation.",
"Remove infected plants immediately."
],

"Potato___healthy": [
"Plant appears healthy.",
"Maintain proper irrigation.",
"Use balanced fertilizers."
],

# PEPPER
"Pepper___Bacterial_spot": [
"Spray copper-based bactericide.",
"Avoid overhead watering.",
"Remove infected leaves."
],

"Pepper___healthy": [
"Plant appears healthy.",
"Ensure good sunlight and watering."
],

# TOMATO
"Tomato___Early_blight": [
"Spray Mancozeb fungicide.",
"Remove infected foliage.",
"Improve air circulation."
],

"Tomato___Late_blight": [
"Apply Metalaxyl + Mancozeb.",
"Destroy infected plants.",
"Avoid wet leaves."
],

"Tomato___Bacterial_spot": [
"Spray Copper hydroxide.",
"Avoid handling plants when wet.",
"Remove infected leaves."
],

"Tomato___healthy": [
"Plant appears healthy.",
"Maintain proper irrigation and nutrients."
],

"Tomato___Leaf_Mold": [
"Reduce humidity around plants.",
"Improve ventilation.",
"Apply Chlorothalonil fungicide."
],

"Tomato___Septoria_leaf_spot": [
"Remove infected leaves.",
"Spray Mancozeb or Chlorothalonil.",
"Avoid overhead watering."
],

"Tomato___Spider_mites_Two_spotted_spider_mite": [
"Spray neem oil.",
"Use insecticidal soap.",
"Maintain proper humidity."
],

"Tomato___Tomato_mosaic_virus": [
"Remove infected plants.",
"Disinfect tools.",
"Use resistant varieties."
],

"Tomato___Target_Spot": [
"Remove infected plant debris.",
"Apply fungicide.",
"Maintain proper spacing."
],

"Tomato___Tomato_YellowLeaf_Curl_Virus": [
"Control whiteflies using insecticide.",
"Remove infected plants.",
"Use resistant varieties."
]

}

# ----------------------
# Prediction Function
# ----------------------
def predict_frames(frames, selected_plant):

    total_frames = len(frames)
    predictions = []
    confidences = []
    selected_plant = selected_plant.strip()

    for frame in frames:
        img_tensor = transform(frame).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.softmax(outputs, dim=1).squeeze() # convert score to percentages

        best_idx = torch.argmax(probs).item()
        best_class = class_names[best_idx]
        best_conf = probs[best_idx].item()
        
        if best_conf < 0.40:
            continue

        predictions.append(best_class)
        confidences.append(best_conf)
    # ----------------------
    # No confident frames
    # ----------------------
    if len(predictions) == 0:
        return {
            "prediction": "No reliable detection",
            "confidence": 0,
            "confidence_level": "Low",
            "plant_name": selected_plant,
            "scientific_name": scientific_names.get(selected_plant, "-"),
            "remedy": "Please upload a clearer video.",
            "total_frames": total_frames,
            "used_frames": 0,
            "reason": "Model could not confidently detect disease."
        }

    # ----------------------
    # Majority Voting
    # ----------------------
    final_prediction = Counter(predictions).most_common(1)[0][0]

    # ----------------------
    # Extract plant and disease
    # ----------------------
    if "___" in final_prediction:
        predicted_plant, disease_type = final_prediction.split("___")
    else:
        parts = final_prediction.split("_", 1)
        predicted_plant = parts[0]
        disease_type = parts[1] if len(parts) > 1 else "Unknown"

    # Key used for remedy lookup
    remedy_key = f"{predicted_plant}___{disease_type}"

    # ----------------------
    # Potato Special Logic
    # ----------------------
    if selected_plant == "Potato":

        if disease_type in potato_diseases:
            plant_name = "Potato"
            remedy_key = f"Potato___{disease_type}"
            disease_display = f"Potato {disease_type.replace('_',' ')}"
        else:
            plant_name = "Potato"
            remedy_key = None
            disease_display = "Disease not detected for Potato"

    else:

        plant_name = predicted_plant
        disease_display = f"{plant_name} {disease_type.replace('_',' ')}"

    # ----------------------
    # Confidence Calculation
    # ----------------------
    matching_confidences = [
        conf for pred, conf in zip(predictions, confidences)
        if pred == final_prediction
    ]

    avg_confidence = sum(matching_confidences) / len(matching_confidences)
    confidence_percent = round(avg_confidence * 100, 2)

    if confidence_percent >= 80:
        confidence_level = "High"

    elif confidence_percent >= 60:
        confidence_level = "Moderate"

    else:
        confidence_level = "Low"

        return {
            "prediction": "Low confidence prediction",
            "confidence": confidence_percent,
            "confidence_level": confidence_level,
            "plant_name": selected_plant,
            "scientific_name": scientific_names.get(selected_plant, "-"),
            "remedy": "Prediction confidence is low. Please upload a clearer video.",
            "total_frames": total_frames,
            "used_frames": len(predictions),
            "reason": "Model predictions were inconsistent across frames."
        }
    # ----------------------
    # Remedies
    # ----------------------
    if remedy_key:
        remedy_list = remedies.get(remedy_key, ["No specific remedy available."])
    else:
        remedy_list = ["Disease not recognized for Potato in the dataset."]

    remedy_text = "\n".join([f"• {r}" for r in remedy_list])

    # ----------------------
    # Final Output
    # ----------------------
    return {
        "prediction": disease_display,
        "confidence": confidence_percent,
        "confidence_level": confidence_level,
        "plant_name": plant_name,
        "scientific_name": scientific_names.get(plant_name, "-"),
        "remedy": remedy_text,
        "total_frames": total_frames,
        "used_frames": len(predictions),
        "reason": f"Prediction was consistent across {len(predictions)} frames."
    }