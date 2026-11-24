# 10
# Get the predictions for the test images
probabilities = model.predict(test_data_gen)
probabilities = [float(p) for p in probabilities]

# Get the test images (since batch size is 128, and there are 50 images, 
# this gets all 50 in one batch)
test_images, _ = next(test_data_gen)

# Plot the images with their predicted probabilities
plotImages(test_images, probabilities)