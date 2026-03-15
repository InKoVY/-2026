
BOT_TOKEN = "8793763513:AAGRBw3eDFgG36ODS2VgmcIhDbCs51G3SM8"


#  АДМИНИСТРАТОРЫ

ADMIN_IDS = [
    7931482896,  
]
DISTRICT_HEADS = {
    # ═══ ЦЕНТРАЛЬНЫЙ РАЙОН ═══
    "central": {
        "name": "Центральный район",          
        "head_name": "Слобода Сергей Владимирович",  
        "telegram_id": 6657002260,              
    },
    
    # ═══ СЕВЕРНЫЙ РАЙОН ═══
    "north": {
        "name": "Северный район",
        "head_name": "Коробка Матвей Александрович",
        "telegram_id": 6735141505,              
    },
    
    # ═══ НЕКЛИНОВСКИЙ РАЙОН ═══
    "NECLINOVSKIY": {
        "name": "Неклиновский район",
        "head_name": "Крашенинников Михаил Андреевич",
        "telegram_id": 6059944882,              
    },
}
DISTRICT_BOUNDARIES = {
    # ═══ ЦЕНТРАЛЬНЫЙ РАЙОН ═══
    "central": {
        "center_lat": 47.22586,    
        "center_lon": 38.92387,    
        "radius_km": 5,           
    },
    
    # ═══ СЕВЕРНЫЙ РАЙОН ═══
    "north": {
        "center_lat": 47.270833,    
        "center_lon": 38.910097,
        "radius_km": 5,          
    },
    
    # ═══ НЕКЛИНОВСКИЙ РАЙОН ═══
    "NECLINOVSKIY": {
        "center_lat": 47.18219,    
        "center_lon": 38.81963,
        "radius_km": 5,
    },
}
CONFIDENCE_THRESHOLD = 0.85
MIN_CONFIDENCE = 0.50
MODEL_PATH = "models/garbage_classifier.pth"

# Где хранить базу данных
DATABASE_PATH = "reports.db"

# Папка для временных файлов ( фото)
TEMP_FOLDER = "temp"