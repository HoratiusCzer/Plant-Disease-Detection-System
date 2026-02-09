#!/usr/bin/env python3
"""
Test script to verify plant detection functionality
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app import is_plant_image

def test_plant_detection():
    """Test plant detection on various images"""
    
    # Test images from the PlantVillage dataset (should be detected as plants)
    plant_images = [
        "PlantVillage/Tomato_healthy/000bf685-b305-408b-91f4-37030f8e62db___GH_HL Leaf 308.1.JPG",
        "PlantVillage/Potato___healthy/00fc2ee5-729f-4757-8aeb-65c3355874f2___RS_HL 1864.JPG",
        "PlantVillage/Pepper__bell___healthy/002f87b7-e1a5-49e5-a422-bb423630ded5___JR_HL 8068.JPG"
    ]
    
    # Test images that should NOT be detected as plants
    non_plant_images = [
        "static/images/crop_background.jpg",  # Background image
        "static/images/crop_background1.jpg"  # Another background image
    ]
    
    print("🧪 Testing Plant Detection Function")
    print("=" * 50)
    
    # Test plant images
    print("\n🌿 Testing PLANT images (should return True):")
    for img_path in plant_images:
        if os.path.exists(img_path):
            result = is_plant_image(img_path)
            status = "✅ PASS" if result else "❌ FAIL"
            print(f"   {status} {img_path}")
        else:
            print(f"   ⚠️  SKIP {img_path} (file not found)")
    
    # Test non-plant images
    print("\n🚗 Testing NON-PLANT images (should return False):")
    for img_path in non_plant_images:
        if os.path.exists(img_path):
            result = is_plant_image(img_path)
            status = "✅ PASS" if not result else "❌ FAIL"
            print(f"   {status} {img_path}")
        else:
            print(f"   ⚠️  SKIP {img_path} (file not found)")
    
    print("\n" + "=" * 50)
    print("🎯 Test completed!")

if __name__ == "__main__":
    test_plant_detection()
