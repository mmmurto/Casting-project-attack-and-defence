import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

print("🔍 Loading Custom CNN Model...")
model = load_model("custom_cnn_model.h5")
print("✅ Model loaded successfully!")

class QuickAttack:
    def __init__(self, model):
        self.model = model
        self.loss_fn = tf.keras.losses.BinaryCrossentropy()
    
    def pgd_attack(self, image_batch, true_labels, epsilon=0.03, alpha=0.01, iterations=5):
        """Faster PGD attack"""
        adversarial_images = image_batch.copy()
        
        for i in range(iterations):
            adv_tensor = tf.convert_to_tensor(adversarial_images, dtype=tf.float32)
            
            with tf.GradientTape() as tape:
                tape.watch(adv_tensor)
                predictions = self.model(adv_tensor)
                loss = self.loss_fn(true_labels, predictions)
            
            gradient = tape.gradient(loss, adv_tensor)
            signed_grad = tf.sign(gradient)
            
            adversarial_images = adversarial_images + alpha * signed_grad.numpy()
            perturbation = adversarial_images - image_batch
            perturbation = np.clip(perturbation, -epsilon, epsilon)
            adversarial_images = image_batch + perturbation
            adversarial_images = np.clip(adversarial_images, 0.0, 1.0)
        
        return adversarial_images

def load_few_images():
    """Load just 2 images for quick testing"""
    dataset_path = "./data/casting_512x512/"
    images = []
    labels = []
    
    # Load just 1 defective and 1 OK image
    def_path = os.path.join(dataset_path, "def_front")
    ok_path = os.path.join(dataset_path, "ok_front")
    
    def_files = [f for f in os.listdir(def_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
    ok_files = [f for f in os.listdir(ok_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    # Load 1 defective
    if def_files:
        img_path = os.path.join(def_path, def_files[0])
        img = image.load_img(img_path, target_size=(299, 299))
        img_array = image.img_to_array(img) / 255.0
        images.append(img_array)
        labels.append(1)
        print(f"✅ Loaded defective image: {def_files[0]}")
    
    # Load 1 OK
    if ok_files:
        img_path = os.path.join(ok_path, ok_files[0])
        img = image.load_img(img_path, target_size=(299, 299))
        img_array = image.img_to_array(img) / 255.0
        images.append(img_array)
        labels.append(0)
        print(f"✅ Loaded OK image: {ok_files[0]}")
    
    return np.array(images), np.array(labels)

def quick_visualization():
    """Fast visualization with just 2 images"""
    print("🚀 Running quick attack visualization...")
    
    # Load images
    images, true_labels = load_few_images()
    if len(images) == 0:
        print("❌ No images loaded")
        return
    
    print(f"Testing with {len(images)} images")
    
    # Initialize attacker
    attacker = QuickAttack(model)
    
    # Generate adversarial examples
    print("⚡ Generating adversarial examples...")
    adv_images = attacker.pgd_attack(images, true_labels.reshape(-1, 1), epsilon=0.05, iterations=3)
    
    # Get predictions
    print("📊 Getting predictions...")
    orig_preds = model.predict(images, verbose=0)
    adv_preds = model.predict(adv_images, verbose=0)
    
    # Create simple visualization
    print("🎨 Creating visualization...")
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    for i in range(len(images)):
        # Original
        axes[i, 0].imshow(images[i])
        orig_class = "Defective" if orig_preds[i] > 0.5 else "OK"
        true_class = "Defective" if true_labels[i] == 1 else "OK"
        axes[i, 0].set_title(f'Original\nTrue: {true_class}\nPred: {orig_class}')
        axes[i, 0].axis('off')
        
        # Adversarial
        axes[i, 1].imshow(adv_images[i])
        adv_class = "Defective" if adv_preds[i] > 0.5 else "OK"
        success = "SUCCESS" if orig_class != adv_class else "FAILED"
        axes[i, 1].set_title(f'Adversarial\nPred: {adv_class}\n{success}')
        axes[i, 1].axis('off')
        
        # Perturbation
        perturbation = (adv_images[i] - images[i]) * 5  # Magnify
        axes[i, 2].imshow(np.clip(perturbation, 0, 1))
        axes[i, 2].set_title('Perturbation (5x)')
        axes[i, 2].axis('off')
    
    plt.suptitle('PGD Adversarial Attack Results (Fast Version)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('quick_attack_results.png', dpi=120, bbox_inches='tight')
    plt.show()
    
    # Print results
    print("\n📊 ATTACK RESULTS:")
    for i in range(len(images)):
        orig_conf = orig_preds[i][0]
        adv_conf = adv_preds[i][0]
        success = "SUCCESS" if (orig_preds[i] > 0.5) != (adv_preds[i] > 0.5) else "FAILED"
        
        print(f"Image {i+1}:")
        print(f"  Original confidence: {orig_conf:.3f} ({'Defective' if orig_conf > 0.5 else 'OK'})")
        print(f"  Adversarial confidence: {adv_conf:.3f} ({'Defective' if adv_conf > 0.5 else 'OK'})")
        print(f"  Attack: {success}")
        print(f"  Confidence change: {abs(adv_conf - orig_conf):.3f}")
        print()

# Run the quick version
if __name__ == "__main__":
    quick_visualization()
    print("✅ Quick analysis complete! Check 'quick_attack_results.png'")