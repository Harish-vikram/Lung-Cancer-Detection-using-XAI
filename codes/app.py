
# Final Function to Process and Display Results
def predict_and_visualize(image_path, output_folder):
    # Load and preprocess the image
    original_image = cv2.imread(image_path)
    image_tensor = preprocess_image(image_path)

    # Classify the image
    predicted_class_label, predicted_class_idx = classify_image(image_path)

    # Save the original image with the prediction label
    save_image_with_label(original_image, predicted_class_label, os.path.join(output_folder, "original_with_label.png"))

    # Generate Grad-CAM heatmap
    heatmap = generate_heatmap(image_tensor, predicted_class_idx)
    heatmap_image = overlay_heatmap(heatmap, original_image)
    cv2.imwrite(os.path.join(output_folder, "gradcam.png"), heatmap_image)

    # Generate LIME explanation
    lime_original, lime_mask, lime_expl, top_label = lime_explanation(image_path, predicted_class_idx)
    cv2.imwrite(os.path.join(output_folder, "lime.png"), lime_mask)

    # Save LIME feature contributions bar chart
    scores = lime_expl.local_exp.get(top_label, [])
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[:10]
    feature_labels = [f"Feature {x[0]}" for x in scores]
    feature_contributions = [x[1] for x in scores]

    plt.figure(figsize=(8, 5))
    plt.barh(feature_labels, feature_contributions, color="blue")
    plt.xlabel("Contribution")
    plt.ylabel("Features")
    plt.title("LIME Feature Contributions")
    plt.gca().invert_yaxis()
    plt.savefig(os.path.join(output_folder, "lime_bar_chart.png"))
    plt.close()

    return {
        "original": "original_with_label.png",
        "lime": "lime.png",
        "gradcam": "gradcam.png",
        "lime_bar_chart": "lime_bar_chart.png"
    }




