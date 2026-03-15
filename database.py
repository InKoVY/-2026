import aiosqlite
import datetime
from config import DATABASE_PATH
async def init_database():
    """
    Создаёт таблицы в базе данных.
    
    Вызывается один раз при запуске бота.
    
    ЧТО ДЕЛАЕТ:
    1. Подключается к файлу reports.db
    2. Создаёт таблицу reports (если её ещё нет)
    3. Создаёт таблицу statistics для статистики
    """

    async with aiosqlite.connect(DATABASE_PATH) as db:
        
        # ТАБЛИЦА ЗАЯВОК 
        await db.execute("""
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                
                -- Информация о пользователе --
                user_id INTEGER NOT NULL,
                username TEXT,
                
                -- Информация о фото --
                photo_path TEXT NOT NULL,
                
                -- Результат анализа --
                classification TEXT,
                confidence REAL,
                
                -- Местоположение --
                latitude REAL,
                longitude REAL,
                address TEXT,
                district TEXT,
                
                -- Статус обработки --
                status TEXT DEFAULT 'pending',
                sent_to TEXT,
                
                -- Временные метки --
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                processed_at TIMESTAMP,
                
                -- Комментарий админа --
                admin_comment TEXT
            )
        """)
        
        #  ТАБЛИЦА СТАТИСТИКИ 
        await db.execute("""
            CREATE TABLE IF NOT EXISTS statistics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date DATE NOT NULL,
                district TEXT NOT NULL,
                total_reports INTEGER DEFAULT 0,
                confirmed_reports INTEGER DEFAULT 0,
                rejected_reports INTEGER DEFAULT 0
            )
        """)
        
        # Сохраняем изменения
        await db.commit()
        
        print("✅ База данных инициализирована")



# СОЗДАНИЕ ЗАЯВКИ

async def create_report(
    user_id: int,              # ID пользователя в Telegram
    username: str,             # Username пользователя
    photo_path: str,           # Путь к сохранённому фото
    classification: str,       # Результат классификации
    confidence: float,         # Уверенность (0.0-1.0)
    latitude: float = None,    # Широта (может быть None)
    longitude: float = None,   # Долгота
    address: str = None,       # Адрес текстом
    district: str = None       # Район
) -> int:
    
    async with aiosqlite.connect(DATABASE_PATH) as db:
        
        # Вставляем данные в таблицу
        cursor = await db.execute("""
            INSERT INTO reports 
            (user_id, username, photo_path, classification, confidence, 
             latitude, longitude, address, district)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (user_id, username, photo_path, classification, confidence,
              latitude, longitude, address, district))
        
        # Сохраняем
        await db.commit()
        
        # Получаем ID созданной заявки
        report_id = cursor.lastrowid
        
        print(f"📝 Создана заявка #{report_id}")
        return report_id


# ОБНОВЛЕНИЕ СТАТУСА ЗАЯВКИ
async def update_report_status(
    report_id: int,        # ID заявки
    status: str,           # Новый статус
    sent_to: str = None    # Кому отправлено
):
    
    async with aiosqlite.connect(DATABASE_PATH) as db:
        await db.execute("""
            UPDATE reports 
            SET status = ?, sent_to = ?, processed_at = ?
            WHERE id = ?
        """, (status, sent_to, datetime.datetime.now(), report_id))
        
        await db.commit()
        print(f"📝 Заявка #{report_id}: статус → '{status}'")


# ПОЛУЧЕНИЕ ЗАЯВКИ ПО ID

async def get_report(report_id: int) -> dict:
   
    async with aiosqlite.connect(DATABASE_PATH) as db:
        # Возвращаем строки как словари
        db.row_factory = aiosqlite.Row
        
        cursor = await db.execute(
            "SELECT * FROM reports WHERE id = ?", 
            (report_id,)
        )
        row = await cursor.fetchone()
        
        if row:
            # Преобразуем Row в обычный dict
            return dict(row)
        return None

# ПОЛУЧЕНИЕ ЗАЯВОК НА ПРОВЕРКЕ

async def get_pending_reports() -> list:
    
    async with aiosqlite.connect(DATABASE_PATH) as db:
        db.row_factory = aiosqlite.Row
        
        cursor = await db.execute(
            "SELECT * FROM reports WHERE status = 'sent_to_admin' ORDER BY created_at"
        )
        rows = await cursor.fetchall()
        
        # Преобразуем в список словарей
        return [dict(row) for row in rows]


# ПОЛУЧЕНИЕ ЗАЯВОК ПОЛЬЗОВАТЕЛЯ

async def get_user_reports(user_id: int, limit: int = 10) -> list:
    
    async with aiosqlite.connect(DATABASE_PATH) as db:
        db.row_factory = aiosqlite.Row
        
        cursor = await db.execute(
            "SELECT * FROM reports WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
            (user_id, limit)
        )
        rows = await cursor.fetchall()
        
        return [dict(row) for row in rows]


# ДОБАВЛЕНИЕ КОММЕНТАРИЯ АДМИНА

async def add_admin_comment(report_id: int, comment: str):

    
    async with aiosqlite.connect(DATABASE_PATH) as db:
        await db.execute(
            "UPDATE reports SET admin_comment = ? WHERE id = ?",
            (comment, report_id)
        )
        await db.commit()