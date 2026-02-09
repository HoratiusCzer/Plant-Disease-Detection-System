#!/usr/bin/env python3
"""
Script to add Nepali translations to plant_disease_new.json
Uses Google Translate API (free) or manual translations
"""

import json

# Sample Nepali translations - you can expand these
nepali_translations = {
    "Tomato_Early_blight": {
        "cause_np": "Alternaria solani ले गर्दा हुने फाइलजस रोग। यो सामान्य रोगजनक संक्रमित बिरुवा मलबा, माटो, वा बीउमा हिउँद मन पराउँछ। रोग हावा, पानी, प्रदूषित औजार, वा संक्रमित रोपहरू मार्फत फैलिन्छ। प्रारम्भिक ब्लाइट गर्मी, नमी भएको अवस्था (75-85°F) मा बढ्दछ जहाँ पानी र सुक्खा बारी-बारी हुन्छ। पोषक तत्वको कमी (विशेष गरी नाइट्रोजन), सुक्खा, वा अन्य रोगहरूले बिरुवालाई बढी संवेदनशील बनाउँछ। फाइलजसले विशेष लक्षणहरू उत्पादन गर्छ - गाढा रिङहरू भएको लक्ष्य जस्तो घाउहरू, सामान्यतया पहिले पुराना, तलका पातहरूमा देखा पर्छ। उच्च नमी र लामो समयसम्म पात भिजेको अवस्था (12 घण्टा भन्दा बढी) ले संक्रमणको जोखिम बढाउँछ।",
        "cure_np": "फाइलजनाशक कार्यक्रम: बिरुवा 8-12 इन्च अग्लो भएमा निवारक फाइलजनाशक लगाउन सुरु गर्नुहोस्। chlorothalonil, mancozeb, वा azoxystrobin भएको संरक्षक फाइलजनाशक हरेक 7-14 दिनमा लगाउनुहोस्। सक्रिय संक्रमणको लागि, azoxystrobin, pyraclostrobin, वा difenoconazole जस्ता प्रणालीगत फाइलजनाशक प्रयोग गर्नुहोस्। उत्तम कभरेजको लागि बिहानै लगाउनुहोस्। गर्मी, नमी भएको मौसम वा सक्रिय रोग अवधिमा हरेक 5-7 दिनमा बढाउनुहोस्। सांस्कृतिक व्यवस्थापन: लक्षण देखाउने सबैभन्दा पुराना पातहरूबाट सुरु गरेर संक्रमित पातहरू तुरुन्त हटाउनुहोस्। उत्कृष्ट हावा प्रवाहको लागि उचित बिरुवा दूरी (24-36 इन्च) सुनिश्चित गर्नुहोस्। बिरुवालाई सीधा राख्न र हावा प्रवाह सुधार्न स्टेकिंग वा केजिंग प्रयोग गर्नुहोस्। पातहरू सुक्खा राख्न ड्रिप सिंचाई वा माटोको सतहमा पानी दिनुहोस्। विशेष गरी साँझमा माथिबाट पानी दिनु हुँदैन। माटो स्प्ल्याश रोक्न बिरुवा वरिपरि मल्च लगाउनुहोस्। पोषण: संतुलित मलबाट उचित माटो उर्वरता कायम राख्नुहोस्। अत्यधिक नाइट्रोजनबाट बच्नुहोस् जसले हरियाली, संवेदनशील वृद्धि बढाउँछ। पर्याप्त पोटासियम र फस्फोरस स्तर सुनिश्चित गर्नुहोस्। कमी संदेह भएमा माइक्रोन्युट्रिएन्टहरूसँग फोलियर फिडिङ विचार गर्नुहोस्। फसल रोटेशन: कम्तिमा 2-3 वर्षको लागि गैर-होस्ट फसलहरू (मकै, बीन्स, साना अन्नहरू) सँग टमाटर रोटेट गर्नुहोस्। टमाटर, आलु, वा खुर्सानी एकै ठाउँमा लगातार रोप्नु हुँदैन। सफाई: फसल काटेपछि तुरुन्त सबै बिरुवा मलबा हटाउनुहोस् र नष्ट गर्नुहोस्। संक्रमित सामग्री कम्पोस्ट गर्नु हुँदैन। मौसम बीचमा स्टेकहरू, केजहरू, र औजारहरू निस्संक्रामक गर्नुहोस्। सफा, रोग-मुक्त बीउ वा रोपहरू प्रयोग गर्नुहोस्।"
    }
}

# Load existing JSON
with open('plant_disease_new.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# Add Nepali translations (using Google Translate API would be better, but for now using manual translations)
# For diseases without translations, we'll use the English text as fallback
for disease in data:
    name = disease['name']
    if name in nepali_translations:
        disease['cause_np'] = nepali_translations[name]['cause_np']
        disease['cure_np'] = nepali_translations[name]['cure_np']
    else:
        # For now, use English as fallback - can be replaced with actual translations
        disease['cause_np'] = disease['cause']
        disease['cure_np'] = disease['cure']

# Save updated JSON
with open('plant_disease_new.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print("✅ Nepali translations added to plant_disease_new.json")
print("Note: Some diseases may still have English text as fallback.")
print("You can add more translations manually or use a translation API.")

