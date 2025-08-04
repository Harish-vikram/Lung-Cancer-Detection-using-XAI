# Classification function
def classify_image(image_path):
    image_tensor = preprocess_image(image_path)
    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted_class = torch.max(outputs, 1)
    return class_labels[predicted_class.item()], predicted_class.item()
