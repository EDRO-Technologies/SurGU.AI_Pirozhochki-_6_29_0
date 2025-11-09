import spacy
from spacy.training import Example
import json
import random
import os
from pathlib import Path

def setup_lightweight_model():
    """Используем более легкую модель"""
    nlp = spacy.blank("ru")
    
    # Добавляем стандартные компоненты
    if "tok2vec" not in nlp.pipe_names:
        nlp.add_pipe("tok2vec")
    if "ner" not in nlp.pipe_names:
        nlp.add_pipe("ner")
    
    return nlp

def train_simple_model(labeled_data_file, output_dir="./trained_model"):
    """Обучение простой модели с правильным форматом spaCy v3"""
    nlp = setup_lightweight_model()
    
    # Загрузка данных
    with open(labeled_data_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Подготовка данных в правильном формате
    train_data = []
    for task in data:
        if 'annotations' in task and task['annotations']:
            text = task['data']['text']
            entities = []
            
            for annotation in task['annotations']:
                for result in annotation['result']:
                    start = result['value']['start']
                    end = result['value']['end']
                    label = result['value']['labels'][0]
                    entities.append((start, end, label))
            
            train_data.append((text, {"entities": entities}))
    
    print(f"Загружено {len(train_data)} примеров для обучения")
    
    # Добавление labels
    ner = nlp.get_pipe("ner")
    all_labels = set()
    for text, annotations in train_data:
        for ent in annotations.get("entities"):
            ner.add_label(ent[2])
            all_labels.add(ent[2])
    
    print(f"Labels для обучения: {list(all_labels)}")
    
    # Создаем Example objects
    examples = []
    for text, annotations in train_data:
        doc = nlp.make_doc(text)
        example = Example.from_dict(doc, annotations)
        examples.append(example)
    
    # Разделяем на train и dev
    random.shuffle(examples)
    split_idx = int(0.8 * len(examples))
    train_examples = examples[:split_idx]
    dev_examples = examples[split_idx:]
    
    print(f"Разделение: {len(train_examples)} train, {len(dev_examples)} dev")
    
    # Обучение
    nlp.begin_training()
    
    best_score = 0
    for epoch in range(4):
        losses = {}
        random.shuffle(train_examples)
        
        # Обучение на train с правильным форматом
        batches = minibatch(train_examples, size=8)
        for batch in batches:
            nlp.update(batch, losses=losses, drop=0.4)
        
        # Валидация на dev
        if epoch % 1 == 0:
            correct = 0
            total = 0
            for example in dev_examples:
                pred_doc = nlp(example.reference.text)
                gold_entities = [(ent.start_char, ent.end_char, ent.label_) for ent in example.reference.ents]
                pred_entities = [(ent.start_char, ent.end_char, ent.label_) for ent in pred_doc.ents]
                
                for gold in gold_entities:
                    if gold in pred_entities:
                        correct += 1
                total += len(gold_entities)
            
            accuracy = correct / total if total > 0 else 0
            print(f"Эпоха {epoch}, Потери: {losses}, Точность: {accuracy:.3f}")
            
            # Сохраняем лучшую модель
            if accuracy > best_score:
                best_score = accuracy
                nlp.to_disk(output_dir)
                print(f"Сохранена модель с точностью {accuracy:.3f}")
    
    # Финальное сохранение
    nlp.to_disk(output_dir)
    print(f"Обучение завершено. Лучшая точность: {best_score:.3f}")
    return nlp

def minibatch(data, size):
    """Создает мини-батчи из данных"""
    for i in range(0, len(data), size):
        yield data[i:i + size]

def test_model(model_path):  
    try:
        nlp = spacy.load(model_path)
        print("Модель загружена успешно!")
    except Exception as e:
        print(f"Ошибка загрузки модели: {e}")
        return

def create_synthetic_data_if_needed(data_file):
    """Создает синтетические данные если мало реальных"""
    with open(data_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if len(data) < 60:
        print("Создание дополнительных синтетических данных...")
        
        templates = [
            "{person} {position} {org} {phone} {email} {website} {address}",
            "{org} {person} {position} контакты: {phone} {email} сайт: {website} адрес: {address}",
            "Контактное лицо: {person} должность: {position} компания: {org} тел: {phone} email: {email} веб: {website} {address}",
            "{person}\n{position}\n{org}\nТел: {phone}\nEmail: {email}\nСайт: {website}\nАдрес: {address}",
            "{org}\n{person} - {position}\n{phone} | {email}\n{website}\n{address}",
            "{person} {position} {org} {phone} {email} {website} {social} {address}",
            "{org} {person} {position} контакты: {phone} {email} сайт: {website} соцсети: {social} адрес: {address}",
        ]
        
        names = ["Иван Петров", "Анна Сидорова", "Петр Иванов", "Мария Козлова", "Сергей Смирнов", 
                 "Мухамед Абдулаев", "Антонов Максим", "Дмитрий Нагиев", "Ростислав Ким", "Андрей Иммершен"]
        
        positions = ["менеджер", "директор", "разработчик", "аналитик", "бухгалтер", "инженер", 
                     "юрист", "адвокат", "продавец", "консультант", "руководитель отдела", "координатор"]
        
        companies = ["ООО Технологии", "АО Рога и копыта", "ИП Сергеев", "Яндекс", "Газпром", 
                     "Лента", "ГСК Югория", "ИП Мехалева", "ОАО Росгосстрах", "ПАО Уралсиб",
                     "Сбербанк", "Тинькофф", "ВТБ", "Альфа-Банк", "МТС"]
        
        domains = ["tech", "company", "business", "corp", "group", "online", "digital", "solutions",
                   "service", "consult", "market", "trade", "industry", "systems", "soft"]

        domend = ["com", "su", "ru"]
        
        cities = ["Москва", "Санкт-Петербург", "Новосибирск", "Екатеринбург", "Казань", 
                  "Нижний Новгород", "Челябинск", "Самара", "Омск", "Ростов-на-Дону"]
        
        streets = ["Ленина", "Гагарина", "Пушкина", "Тверская", "Невский", "Мира", "Советская",
                   "Кирова", "Лесная", "Центральная", "Молодежная", "Школьная", "Садовоя"]
        
        for i in range(460):
            name = random.choice(names)
            position = random.choice(positions)
            company = random.choice(companies)
            phone = f"{random.choice([+7, 8])}{random.choice([900, 901, 909, 951, 988, 800, 880])}{random.randint(1000000, 9999999)}"
            email = f"{name.split()[0].lower()}@{random.choice(domains)}.{random.choice(domend)}"
            
            # Генерация веб-сайта
            website_variants = [
                f"www.{random.choice(domains)}.ru",
                f"https://{random.choice(domains)}.ru",
                f"http://www.{random.choice(domains)}.com",
                f"{company.split()[-1].lower()}.ru",
                f"{random.choice(domains)}-company.ru"
            ]
            website = random.choice(website_variants)
            # Соц сетей
            social_networks = [
                f"t.me/{name.split()[0].lower()}",
                f"tg{name.split()[0].lower()}",
                f"@{name.split()[0].lower()}",
                f"vk.com/{name.split()[0].lower()}",
                f"facebook.com/{name.split()[0].lower()}",
                f"linkedin.com/in/{name.split()[0].lower()}",
                f"instagram.com/{name.split()[0].lower()}"
            ]
            social = random.choice(social_networks)
            # Генерация адреса
            address_variants = [
                f"г. {random.choice(cities)}, ул. {random.choice(streets)}, д. {random.randint(1, 200)}",
                f"{random.choice(cities)}, пр. {random.choice(streets)}, {random.randint(1, 200)}",
                f"г. {random.choice(cities)}, ул. {random.choice(streets)}, д. {random.randint(1, 200)}, оф. {random.randint(1, 50)}",
                f"{random.choice(cities)}, {random.choice(streets)} {random.randint(1, 200)}",
                f"адрес: {random.choice(cities)}, {random.choice(streets)}, {random.randint(1, 200)}"
            ]
            address = random.choice(address_variants)
            
            template = random.choice(templates)
            text = template.format(
                person=name, position=position, org=company, phone=phone, 
                email=email, website=website, address=address, social=social
            )
            
            # Создаем аннотации
            entities = []
            
            # PERSON
            if name in text:
                entities.append((text.find(name), text.find(name) + len(name), "PERSON"))
            
            # POSITION
            if position in text:
                entities.append((text.find(position), text.find(position) + len(position), "POSITION"))
            
            # ORG
            if company in text:
                entities.append((text.find(company), text.find(company) + len(company), "ORG"))
            
            # PHONE
            if phone in text:
                entities.append((text.find(phone), text.find(phone) + len(phone), "PHONE"))
            
            # EMAIL
            if email in text:
                entities.append((text.find(email), text.find(email) + len(email), "EMAIL"))
            
            # WEBSITE
            if website in text:
                entities.append((text.find(website), text.find(website) + len(website), "WEBSITE"))
            
            # ADDRESS
            if address in text:
                entities.append((text.find(address), text.find(address) + len(address), "ADDRESS"))
                
            # SOCIAL
            if social in text:
                entities.append((text.find(social), text.find(social) + len(social), "SOCIAL"))
                
            data.append({
                "data": {"text": text},
                "annotations": [{
                    "result": [
                        {
                            "value": {
                                "start": start,
                                "end": end,
                                "text": text[start:end],
                                "labels": [label]
                            }
                        } for start, end, label in entities if start != -1
                    ]
                }]
            })
        
        with open("augmented_data.json", 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return "augmented_data.json"
    
    return data_file

if __name__ == "__main__":
    print("ЗАПУСК ОБУЧЕНИЯ (spaCy v3 формат)")
    
    # Проверяем наличие данных
    data_file = "update.json"
    if not os.path.exists(data_file):
        print(f"Файл с данными {data_file} не найден")
        exit(1)
    
    # Увеличиваем данные если нужно
    data_file = create_synthetic_data_if_needed(data_file)
    
    # Обучаем модель
    try:
        trained_model = train_simple_model(data_file, "./trained_model")
        print(f"\nМодель сохранена в ./trained_model/")
        
    except Exception as e:
        print(f"Ошибка во время обучения: {e}")
        import traceback
        traceback.print_exc()