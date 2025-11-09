import cv2
import pytesseract
import numpy as np
import re
import spacy
import json
import os
from pathlib import Path
from datetime import datetime

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

class SimpleTextExtractor:
    def __init__(self):
        pass

    def multi_angle_ocr(self, image_path):
        """Пробует распознавание под разными углами и возвращает лучший результат"""
        image = cv2.imread(image_path)
        if image is None:
            print("Не удалось загрузить изображение")
            return ""
        
        best_text = ""
        best_angle = 0
        max_text_length = 0
        
        print("Поиск оптимального угла для распознавания:")
        
        # Пробуем углы от -24 до 25 градусов
        for angle in range(-28, 29, 2):
            # Поворачиваем изображение
            height, width = image.shape[:2]
            center = (width // 2, height // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(image, rotation_matrix, (width, height),
                                    flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            
            # Конвертируем в grayscale и улучшаем качество
            gray = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)
            
            # Улучшаем контраст
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            
            # Распознаем текст
            try:
                text = pytesseract.image_to_string(enhanced, lang='rus+eng')
                text_length = len(text.strip())
                
                ###################################print(f"Угол {angle:2d}°: символов - {text_length:3d}")
                
                if text_length > max_text_length:
                    max_text_length = text_length
                    best_text = text
                    best_angle = angle
                    
            except Exception as e:
                print(f"Ошибка при угле {angle}°: {e}")
        
        print(f"✓ Найден лучший угол: {best_angle}°")
        return best_text

    def clean_text_to_single_line(self, text):
        """Очищает текст и преобразует в одну строку"""
        if not text:
            return ""
        
        # Разделяем на строки и очищаем
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        # Объединяем все строки в одну
        single_line = " ".join(lines)
        
        # Убираем лишние пробелы
        single_line = re.sub(r'\s+', ' ', single_line).strip()
        
        return single_line

    def extract_text_from_card(self, image_path):
        """Основная функция для извлечения текста в одну строку"""
        print(f"Обработка изображения: {image_path}")
        
        # Распознавание текста под разными углами
        raw_text = self.multi_angle_ocr(image_path)
        
        if not raw_text or not raw_text.strip():
            return "Текст не распознан"
        
        # Очистка и преобразование в одну строку
        single_line_text = self.clean_text_to_single_line(raw_text)
        
        return single_line_text

# Функция для сохранения результатов в JSON
def save_results_to_json(image_path, doc, output_dir="./results"):
    """
    Сохраняет результаты распознавания в JSON файл
    
    Args:
        image_path (str): Путь к исходному изображению
        doc: spaCy doc объект с распознанными сущностями
        output_dir (str): Директория для сохранения результатов
    """
    
    # Создаем директорию если ее нет
    os.makedirs(output_dir, exist_ok=True)
    
    # Получаем имя файла без расширения
    image_name = Path(image_path).stem
    json_filename = f"{image_name}.json"
    json_path = os.path.join(output_dir, json_filename)
    
    # Собираем все возможные labels
    all_possible_labels = ["PERSON", "POSITION", "ORG", "PHONE", "EMAIL", 
                          "WEBSITE", "SOCIAL", "ADDRESS", "OTHER"]
    
    # Группируем сущности по labels
    entities_by_label = {}
    for label in all_possible_labels:
        entities_by_label[label] = []
    
    # Заполняем найденные сущности
    for ent in doc.ents:
        if ent.label_ in entities_by_label:
            entities_by_label[ent.label_].append(ent.text)
    
    # Создаем структуру данных
    result_data = {
        "metadata": {
            "source_image": image_path,
            "image_name": Path(image_path).name,
            "processing_date": datetime.now().isoformat(),
            "model_version": "business_card_ner_v1",
            "text_length": len(doc.text),
            "entities_found": len(doc.ents)
        },
        "recognized_text": doc.text,
        "entities": {
            label: {
                "found": len(entities) > 0,
                "count": len(entities),
                "values": entities if entities else "Не обнаружено"
            }
            for label, entities in entities_by_label.items()
        },
        "raw_entities": [
            {
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char
            }
            for ent in doc.ents
        ]
    }
    
    # Сохраняем в JSON (перезаписываем если файл существует)
    try:
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, ensure_ascii=False, indent=2)
        
        print(f"Результаты сохранены в: {json_path}")
        return json_path
        
    except Exception as e:
        print(f"Ошибка сохранения JSON: {e}")
        return None

def test_trained_model_and_save(model_path, image_path, output_dir="./results"):
    """
    Тестирует модель и сохраняет результаты в JSON
    
    Args:
        model_path (str): Путь к обученной модели
        image_path (str): Путь к изображению для обработки
        output_dir (str): Директория для сохранения JSON
    """
    
    # Извлекаем текст с изображения
    extractor = SimpleTextExtractor()
    text = extractor.extract_text_from_card(image_path)
    
    if not text or text == "Текст не распознан":
        print("Не удалось извлечь текст с изображения")
        return None
    
    print(f"Распознанный текст: {text}")
    
    # Загружаем модель
    try:
        nlp = spacy.load(model_path)
        print("Модель загружена успешно!")
    except Exception as e:
        print(f"Модель не найдена: {e}")
        return None
    
    # Обрабатываем текст моделью
    doc = nlp(text)
    
    # Сохраняем результаты в JSON
    json_path = save_results_to_json(image_path, doc, output_dir)
    return json_path

def read_results_json(json_path):
    """Читает и анализирует сохраненные результаты"""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"\nАнализ результатов из: {Path(json_path).name}")
        print(f"Исходное изображение: {data['metadata']['image_name']}")
        print(f"Найдено сущностей: {data['metadata']['entities_found']}")
        
        print("\nОбнаруженные сущности:")
        for label, info in data['entities'].items():
            status = "+" if info['found'] else "-"
            print(f"  {status} {label}: {info['values']}")
        
        return data
        
    except Exception as e:
        print(f"Ошибка чтения JSON: {e}")
        return None

# Простая версия для быстрого использования
def extract_text_single_line(image_path):
    """Простая функция извлечения текста в одну строку"""
    extractor = SimpleTextExtractor()
    text = extractor.extract_text_from_card(image_path)   
    return text

# Использование
if __name__ == "__main__":
    # Пути к файлам
    image_path = "images/card_08.jpg"
    model_path = "./trained_model"
    
    # Обрабатываем изображение и сохраняем результаты
    json_path = test_trained_model_and_save(model_path, image_path)
    
    if json_path:
        # Показываем содержимое созданного файла
        read_results_json(json_path)
    else:
        print("Не удалось обработать изображение")