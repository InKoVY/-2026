import os
import re
import asyncio
from datetime import datetime
from typing import Optional

from telegram import (
    Update,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    ReplyKeyboardMarkup,
    KeyboardButton,
)
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    ConversationHandler,
    filters,
    ContextTypes,
)

from config import (
    BOT_TOKEN,
    ADMIN_IDS,
    DISTRICT_HEADS,
    DISTRICT_BOUNDARIES,
    CONFIDENCE_THRESHOLD,
    TEMP_FOLDER,
)

from database import (
    init_database,
    create_report,
    update_report_status,
    get_report,
    get_pending_reports,
    get_user_reports,
)

from classifier import classifier
from ai_detector import ai_detector

from geo_utils import (
    analyze_exif_full,
    get_exif_summary,
    format_exif_report,
    extract_location_from_metadata,
    get_address_from_coords,
    determine_district_strict,
    detect_location_by_ocr,
)

BTN_SEND_PHOTO = r"^(?:📸\ufe0f?\s*)?Отправить\s*фото\s*$"
BTN_MY_REPORTS = r"^(?:📋\ufe0f?\s*)?Мои\s*репорты\s*$"
BTN_HELP      = r"^(?:❓\ufe0f?\s*)?Помощь\s*$"
BTN_ADMIN     = r"^(?:🔧\ufe0f?\s*)?Админ-?панель\s*$"
BTN_CANCEL    = r"^(?:❌\ufe0f?\s*)?Отмена\s*$"

CB_DISTRICT_PREFIX = "district_"
CB_SEND_LOCATION = "send_location"
CB_CONFIRM = "confirm_report"
CB_CANCEL_INLINE = "cancel"
CB_SHOW_EXIF = "show_exif"
CB_ADM_PREFIX = "adm_"

WAITING_PHOTO, WAITING_LOCATION, WAITING_CONFIRMATION = range(3)

print("=" * 60)
print("🚀 ИНИЦИАЛИЗАЦИЯ")
print("=" * 60)
os.makedirs(TEMP_FOLDER, exist_ok=True)

print("🔄 Загрузка классификатора...")
if classifier.load_model():
    print("✅ Классификатор готов")
else:
    print("⚠️ Классификатор не загружен")


def is_admin(user_id: int) -> bool:
    return user_id in ADMIN_IDS


def menu(user_id: int) -> ReplyKeyboardMarkup:
    kb = [["📸 Отправить фото"], ["📋 Мои репорты", "❓ Помощь"]]
    if is_admin(user_id):
        kb.append(["🔧 Админ-панель"])
    return ReplyKeyboardMarkup(kb, resize_keyboard=True)


def status_text(s: str) -> str:
    return {
        "pending": "⏳ Ожидает",
        "sent_to_admin": "👀 На проверке",
        "sent_to_head": "✅ Отправлено главе",
        "confirmed": "✅ Подтверждено",
        "rejected": "❌ Отклонено",
    }.get(s, s)


def probs_text(probs: dict) -> str:
    if not probs:
        return "—"
    lines = []
    for ck, p in sorted(probs.items(), key=lambda x: x[1], reverse=True):
        lines.append(f"{classifier.get_class_name_ru(ck)} — {int(p * 100)}%")
    return "\n".join(lines)


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE):
    print(f"❌ Ошибка: {context.error}")


async def download_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> str:
    photo = update.message.photo[-1]
    tg_file = await context.bot.get_file(photo.file_id)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = update.effective_user.id
    path = os.path.join(TEMP_FOLDER, f"{uid}_{ts}.jpg")
    await tg_file.download_to_drive(path)
    return path


async def download_document_image(update: Update, context: ContextTypes.DEFAULT_TYPE) -> str:
    doc = update.message.document
    tg_file = await context.bot.get_file(doc.file_id)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = update.effective_user.id
    filename = doc.file_name or "image.jpg"
    path = os.path.join(TEMP_FOLDER, f"{uid}_{ts}_{filename}")
    await tg_file.download_to_drive(path)
    return path


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    text = (
        f"👋 Привет, {user.first_name}!\n\n"
        "Я бот для обнаружения свалок 🗑️\n\n"
        "Как пользоваться:\n"
        "1) Нажмите «📸 Отправить фото»\n"
        "2) Пришлите фото\n"
        "3) Я проверю его в 2 этапа:\n"
        "   • AI / не AI\n"
        "   • свалка / стройматериалы / другое\n\n"
        "Совет: отправляйте как ФАЙЛ/ДОКУМЕНТ 📎, чтобы EXIF/GPS не пропали.\n\n"
        "⬇️ Выберите действие:"
    )
    await update.message.reply_text(text, reply_markup=menu(user.id))


async def btn_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    text = (
        "❓ ПОМОЩЬ\n\n"
        "📸 Отправить фото — новая заявка\n"
        "📋 Мои репорты — ваши заявки\n\n"
        "Проверка идёт в 2 этапа:\n"
        "1) AI-детектор\n"
        "2) Классификатор: свалка / стройматериалы / другое\n\n"
        "Если EXIF/GPS нет — бот попробует OCR, потом попросит район/геолокацию."
    )
    await update.message.reply_text(text, reply_markup=menu(user.id))


async def btn_reports(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    reports = await get_user_reports(user.id, limit=10)

    if not reports:
        await update.message.reply_text(
            "📭 У вас пока нет заявок.\n\nНажмите «📸 Отправить фото» чтобы создать первую.",
            reply_markup=menu(user.id),
        )
        return

    text = "📋 ВАШИ ЗАЯВКИ\n\n"
    for r in reports:
        dt = (r.get("created_at") or "")[:16]
        st = status_text(r.get("status", "—"))
        district = DISTRICT_HEADS.get(r.get("district"), {}).get("name", "—")
        text += f"📌 #{r['id']} | {dt}\n📍 {district}\n{st}\n\n"

    await update.message.reply_text(text, reply_markup=menu(user.id))


async def btn_admin_panel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    if not is_admin(user.id):
        await update.message.reply_text("⛔ Нет доступа", reply_markup=menu(user.id))
        return
    pending = await get_pending_reports()
    await update.message.reply_text(
        f"🔧 Админ-панель\n\n👀 На проверке: {len(pending)}\n\nКоманда: /pending",
        reply_markup=menu(user.id),
    )


async def cmd_pending(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    if not is_admin(user.id):
        await update.message.reply_text("⛔ Нет доступа")
        return

    reports = await get_pending_reports()
    if not reports:
        await update.message.reply_text("📭 Нет заявок на проверке")
        return

    await update.message.reply_text(f"📬 Заявок на проверке: {len(reports)}")

    for r in reports[:5]:
        text = (
            f"📋 Заявка #{r['id']}\n"
            f"👤 От: {r.get('username')}\n"
            f"📊 Уверенность: {int((r.get('confidence') or 0) * 100)}%"
        )
        kb = InlineKeyboardMarkup([[
            InlineKeyboardButton("✅ Принять", callback_data=f"{CB_ADM_PREFIX}yes_{r['id']}"),
            InlineKeyboardButton("❌ Отклонить", callback_data=f"{CB_ADM_PREFIX}no_{r['id']}"),
        ]])

        try:
            with open(r["photo_path"], "rb") as ph:
                await update.message.reply_photo(ph, caption=text, reply_markup=kb)
        except Exception:
            await update.message.reply_text(text, reply_markup=kb)


async def btn_cancel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    user = update.effective_user
    context.user_data.clear()
    await update.message.reply_text("❌ Отменено.\n\n⬇️ Выберите действие:", reply_markup=menu(user.id))
    return ConversationHandler.END


async def btn_send_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    context.user_data.clear()
    kb = ReplyKeyboardMarkup([["❌ Отмена"]], resize_keyboard=True, one_time_keyboard=True)
    await update.message.reply_text(
        "📸 Пришлите фото свалки.\n\n"
        "Совет: лучше отправлять как ФАЙЛ/ДОКУМЕНТ 📎\n\n"
        "Или нажмите «❌ Отмена».",
        reply_markup=kb,
    )
    return WAITING_PHOTO


async def process_image_file(update: Update, context: ContextTypes.DEFAULT_TYPE, path: str) -> int:
    user = update.effective_user
    context.user_data["photo_path"] = path

    # 0. EXIF
    exif_data = analyze_exif_full(path)
    context.user_data["exif_data"] = exif_data
    await update.message.reply_text(f"📋 EXIF:\n\n{get_exif_summary(exif_data)}")

    # 1. ЭТАП 1 — AI detector
    ai = ai_detector.detect(path)
    ai_conf = ai.get("confidence", 0.0)
    ai_reasons = ai.get("reasons", [])
    ai_reasons_text = "\n".join([f"• {r}" for r in ai_reasons[:4]]) if ai_reasons else "• Нет данных"

    # 1.1 Явный AI -> сразу отклоняем
    if ai.get("is_ai_generated"):
        await update.message.reply_text(
            "🚫 Фото отклонено!\n\n"
            "🤖 Первый этап проверки показал высокую вероятность AI-генерации.\n"
            f"📊 Уверенность: {int(ai_conf * 100)}%\n\n"
            f"📝 Причины:\n{ai_reasons_text}\n\n"
            "🔄 Пожалуйста, отправьте реальное фото 📸",
            reply_markup=menu(user.id),
        )
        context.user_data.clear()
        return ConversationHandler.END

    # 1.2 Подозрение на AI
    suspicious_ai = ai.get("suspicious", False)
    if suspicious_ai:
        await update.message.reply_text(
            "⚠️ Фото подозрительно похоже на AI\n\n"
            f"📊 Уверенность: {int(ai_conf * 100)}%\n\n"
            f"📝 Причины:\n{ai_reasons_text}\n\n"
            "➡️ Продолжаю второй этап проверки.\n"
            "Если это свалка — заявка пойдёт на проверку админу."
        )

    # 2. ЭТАП 2 — classifier
    cls = classifier.classify(path)
    if cls.get("class") == "error":
        await update.message.reply_text(
            "❌ Ошибка анализа изображения.\n"
            "Попробуйте другое фото.",
            reply_markup=menu(user.id),
        )
        context.user_data.clear()
        return ConversationHandler.END

    context.user_data["classification"] = cls
    probs = cls.get("probabilities", {})
    predicted = cls["class"]
    conf_percent = int(cls.get("confidence", 0) * 100)

    await update.message.reply_text(
        "🧠 Второй этап проверки завершён\n\n"
        f"📌 На фото обнаружено: {classifier.get_class_name_ru(predicted)}\n"
        f"📊 Уверенность: {conf_percent}%\n\n"
        f"📈 Вероятности:\n{probs_text(probs)}"
    )

    # 2.1 НЕ СВАЛКА
    if predicted != "garbage":
        if predicted == "construction":
            reason = "🏗️ На фото обнаружены стройматериалы."
        else:
            reason = "❓ На фото не обнаружена свалка."

        if suspicious_ai:
            reason += "\n⚠️ Дополнительно: фото имеет признаки AI-генерации."

        await update.message.reply_text(
            "❌ Заявка не создана.\n\n"
            f"📝 Причина:\n{reason}\n\n"
            "🔄 Попробуйте другое фото 📸",
            reply_markup=menu(user.id),
        )
        context.user_data.clear()
        return ConversationHandler.END

    # 2.2 ЭТО СВАЛКА
    no_exif = not exif_data.get("has_exif", False)

    # ЖЁСТКОЕ ДОПОЛНИТЕЛЬНОЕ ПРАВИЛО:
    # если это свалка, EXIF нет и есть даже умеренное подозрение на AI — только админу
    if predicted == "garbage" and no_exif and ai_conf >= 0.25:
        suspicious_ai = True
        await update.message.reply_text(
            "⚠️ Фото будет отправлено только на проверку админу.\n\n"
            "Причина:\n"
            "• На фото обнаружена свалка 🗑️\n"
            "• EXIF-данные отсутствуют ❌\n"
            f"• Есть подозрение на AI: {int(ai_conf * 100)}%\n\n"
            "➡️ Продолжаю определение местоположения..."
        )
    else:
        await update.message.reply_text(
            "✅ На фото обнаружена свалка 🗑️\n"
            "⏳ Определяю местоположение..."
        )

    context.user_data["suspicious_ai"] = suspicious_ai
    context.user_data["ai_confidence"] = ai_conf
    context.user_data["ai_reasons"] = ai_reasons

    # 3. EXIF/XMP location
    meta_loc = await asyncio.to_thread(extract_location_from_metadata, path)
    if meta_loc.get("found"):
        lat = meta_loc["latitude"]
        lon = meta_loc["longitude"]
        src = meta_loc.get("source", "unknown")

        address = await get_address_from_coords(lat, lon)
        district = determine_district_strict(lat, lon)

        context.user_data["latitude"] = lat
        context.user_data["longitude"] = lon
        context.user_data["address"] = address
        context.user_data["district"] = district
        context.user_data["location_source"] = src

        await update.message.reply_text(
            f"📍 Координаты найдены по метаданным ✅\n"
            f"Источник: {src.upper()}\n"
            f"Координаты: {lat:.6f}, {lon:.6f}\n"
            f"Адрес: {address[:160]}"
        )
        return await show_confirmation(update, context)

    # 4. OCR
    city = None
    try:
        from config import CITY_NAME
        city = CITY_NAME
    except Exception:
        city = None

    await update.message.reply_text("📝 GPS нет. Пробую определить место по тексту на фото (OCR)…")
    ocr_loc = await detect_location_by_ocr(path, city=city)

    if ocr_loc.get("found"):
        lat = ocr_loc["latitude"]
        lon = ocr_loc["longitude"]
        address = ocr_loc.get("address", "—")
        district = determine_district_strict(lat, lon)

        context.user_data["latitude"] = lat
        context.user_data["longitude"] = lon
        context.user_data["address"] = address
        context.user_data["district"] = district
        context.user_data["location_source"] = "ocr"

        msg = (
            "✅ Место определено по тексту на фото (OCR)\n\n"
            f"📊 Точность: {int(ocr_loc.get('confidence', 0) * 100)}%\n"
            f"🏠 Адрес: {address[:160]}\n"
            f"📍 Координаты: {lat:.6f}, {lon:.6f}"
        )
        await update.message.reply_text(msg)
        return await show_confirmation(update, context)

    # 5. Ручной выбор
    await update.message.reply_text(
        "📍 Не удалось определить место автоматически.\n\n"
        "Выберите район кнопкой или отправьте геолокацию вручную."
    )

    kb_rows = [[InlineKeyboardButton(f"📍 {info['name']}", callback_data=f"{CB_DISTRICT_PREFIX}{key}")]
               for key, info in DISTRICT_HEADS.items()]
    kb_rows.append([InlineKeyboardButton("📍 Отправить геолокацию", callback_data=CB_SEND_LOCATION)])

    await update.message.reply_text("👇 Выберите вариант:", reply_markup=InlineKeyboardMarkup(kb_rows))
    return WAITING_LOCATION


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    await update.message.reply_text("⏳ Получил фото. Анализирую... 🔍")
    path = await download_photo(update, context)
    return await process_image_file(update, context, path)


async def handle_document_image(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    await update.message.reply_text("📎 Получил фото как файл (без сжатия). Анализирую... 🔍")
    path = await download_document_image(update, context)
    return await process_image_file(update, context, path)


async def handle_location(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    user = update.effective_user
    loc = update.message.location
    lat, lon = loc.latitude, loc.longitude

    address = await get_address_from_coords(lat, lon)
    district = determine_district_strict(lat, lon)

    context.user_data["latitude"] = lat
    context.user_data["longitude"] = lon
    context.user_data["address"] = address
    context.user_data["district"] = district
    context.user_data["location_source"] = "manual_location"

    await update.message.reply_text("📍 Геолокация получена ✅", reply_markup=menu(user.id))
    return await show_confirmation(update, context)


async def cb_choose_district(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    query = update.callback_query
    await query.answer()

    user = update.effective_user
    data = query.data

    if data == CB_SEND_LOCATION:
        kb = ReplyKeyboardMarkup(
            [[KeyboardButton("📍 Отправить геолокацию", request_location=True)]],
            resize_keyboard=True,
            one_time_keyboard=True,
        )
        await query.edit_message_text("📍 Хорошо, отправьте геолокацию кнопкой ниже 👇")
        await context.bot.send_message(chat_id=user.id, text="👇 Нажмите кнопку:", reply_markup=kb)
        return WAITING_LOCATION

    if not data.startswith(CB_DISTRICT_PREFIX):
        await query.edit_message_text("❌ Неизвестная кнопка.")
        return WAITING_LOCATION

    district_key = data.replace(CB_DISTRICT_PREFIX, "", 1)

    if district_key not in DISTRICT_HEADS or district_key not in DISTRICT_BOUNDARIES:
        await query.edit_message_text("❌ Район не настроен в config.py.")
        return WAITING_LOCATION

    bounds = DISTRICT_BOUNDARIES[district_key]
    lat = bounds["center_lat"]
    lon = bounds["center_lon"]

    context.user_data["district"] = district_key
    context.user_data["latitude"] = lat
    context.user_data["longitude"] = lon
    context.user_data["location_source"] = "manual_district"

    await query.edit_message_text(
        f"✅ Выбран район: {DISTRICT_HEADS[district_key]['name']}\n"
        f"⏳ Определяю адрес…"
    )

    address = await get_address_from_coords(lat, lon)
    context.user_data["address"] = address

    return await show_confirmation_from_bot(context.bot, user.id, context)


async def show_confirmation(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    user = update.effective_user
    return await show_confirmation_from_bot(context.bot, user.id, context)


async def show_confirmation_from_bot(bot, chat_id: int, context: ContextTypes.DEFAULT_TYPE) -> int:
    d = context.user_data
    conf = d["classification"]["confidence"]
    percent = int(conf * 100)

    addr = d.get("address", "—")
    dist = d.get("district")
    dist_name = DISTRICT_HEADS.get(dist, {}).get("name", "НЕ ОПРЕДЕЛЁН")
    head_name = DISTRICT_HEADS.get(dist, {}).get("head_name", "—")

    src = (d.get("location_source") or "—").upper()
    suspicious_ai = d.get("suspicious_ai", False)
    ai_conf = d.get("ai_confidence", 0.0)

    if suspicious_ai:
        route = (
            "🤖 Есть подозрение на AI-генерацию.\n"
            f"📊 Уровень подозрения: {int(ai_conf * 100)}%\n"
            "👀 Заявка будет отправлена только админу на проверку."
        )
    elif dist in DISTRICT_HEADS and conf >= CONFIDENCE_THRESHOLD:
        route = f"📤 Заявка будет отправлена главе района: {dist_name}"
    else:
        route = "👀 Заявка будет отправлена админу на проверку."

    text = (
        "📋 Подтверждение заявки\n\n"
        f"🗑️ Свалка: {percent}%\n"
        f"📍 Источник локации: {src}\n\n"
        f"🏠 Адрес: {addr[:160]}\n"
        f"🏘 Район: {dist_name}\n"
        f"👤 Ответственный: {head_name}\n\n"
        f"{route}\n\n"
        "Отправить заявку?"
    )

    kb = InlineKeyboardMarkup([
        [
            InlineKeyboardButton("✅ Отправить", callback_data=CB_CONFIRM),
            InlineKeyboardButton("❌ Отмена", callback_data=CB_CANCEL_INLINE),
        ],
        [InlineKeyboardButton("📋 Полный EXIF", callback_data=CB_SHOW_EXIF)],
    ])

    await bot.send_message(chat_id=chat_id, text=text, reply_markup=kb)
    return WAITING_CONFIRMATION


async def cb_confirm(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    q = update.callback_query
    await q.answer()
    user = update.effective_user
    d = context.user_data

    if q.data == CB_SHOW_EXIF:
        await context.bot.send_message(chat_id=user.id, text=format_exif_report(d.get("exif_data", {})))
        return WAITING_CONFIRMATION

    if q.data == CB_CANCEL_INLINE:
        context.user_data.clear()
        try:
            await q.edit_message_text("❌ Отменено.")
        except Exception:
            pass
        await context.bot.send_message(chat_id=user.id, text="⬇️ Выберите действие:", reply_markup=menu(user.id))
        return ConversationHandler.END

    if q.data != CB_CONFIRM:
        return WAITING_CONFIRMATION

    rid = await create_report(
        user_id=user.id,
        username=user.username or user.first_name,
        photo_path=d["photo_path"],
        classification=d["classification"]["class"],
        confidence=d["classification"]["confidence"],
        latitude=d.get("latitude"),
        longitude=d.get("longitude"),
        address=d.get("address"),
        district=d.get("district"),
    )

    sent_to = await route_report(context.bot, rid, d)

    if sent_to == "head":
        dist_name = DISTRICT_HEADS.get(d.get("district"), {}).get("name", "район")
        await q.edit_message_text(f"✅ Заявка #{rid} отправлена главе: {dist_name}")
    else:
        await q.edit_message_text(f"📝 Заявка #{rid} отправлена админу на проверку.")

    context.user_data.clear()
    await context.bot.send_message(chat_id=user.id, text="⬇️ Выберите действие:", reply_markup=menu(user.id))
    return ConversationHandler.END


async def route_report(bot, report_id: int, data: dict) -> str:
    """
    Двухэтапная маршрутизация:
    1. Если есть подозрение на AI -> только админу
    2. Если уверенность классификатора низкая -> админу
    3. Если район не определён -> админу
    4. Иначе -> главе района
    """
    conf = data["classification"]["confidence"]
    district = data.get("district")
    suspicious_ai = data.get("suspicious_ai", False)

    if suspicious_ai:
        print("   👀 Маршрут: админу (подозрение на AI)")
        await send_to_admin(bot, report_id, data)
        await update_report_status(report_id, "sent_to_admin")
        return "admin"

    if conf < CONFIDENCE_THRESHOLD:
        print("   👀 Маршрут: админу (низкая уверенность классификатора)")
        await send_to_admin(bot, report_id, data)
        await update_report_status(report_id, "sent_to_admin")
        return "admin"

    if not district or district not in DISTRICT_HEADS or not DISTRICT_HEADS[district].get("telegram_id"):
        print("   👀 Маршрут: админу (район не определён)")
        await send_to_admin(bot, report_id, data)
        await update_report_status(report_id, "sent_to_admin")
        return "admin"

    print(f"   📤 Маршрут: главе района {district}")
    await send_to_head(bot, report_id, data, district)
    await update_report_status(report_id, "sent_to_head", district)
    return "head"


async def send_to_head(bot, report_id: int, data: dict, district: str):
    head = DISTRICT_HEADS.get(district)
    if not head:
        return

    lat = data.get("latitude", 0)
    lon = data.get("longitude", 0)
    percent = int(data["classification"]["confidence"] * 100)

    text = (
        f"🚨 Новая заявка о свалке #{report_id}\n\n"
        f"📍 Адрес: {data.get('address', '—')}\n"
        f"🗺 Карта: https://maps.google.com/?q={lat},{lon}\n"
        f"📊 Уверенность ИИ: {percent}%\n"
        f"👤 Отправитель: {data.get('username', '—')}"
    )

    try:
        with open(data["photo_path"], "rb") as ph:
            await bot.send_photo(chat_id=head["telegram_id"], photo=ph, caption=text)
    except Exception as e:
        print(f"send_to_head error: {e}")


async def send_to_admin(bot, report_id: int, data: dict):
    percent = int(data["classification"]["confidence"] * 100)
    dist = data.get("district")
    dist_name = DISTRICT_HEADS.get(dist, {}).get("name", "—")
    ai_conf = int(data.get("ai_confidence", 0) * 100)

    text = (
        f"👀 На проверку #{report_id}\n\n"
        f"📍 Адрес: {data.get('address', '—')}\n"
        f"🏘 Район: {dist_name}\n"
        f"📊 Уверенность ИИ (свалка): {percent}%\n"
        f"🤖 AI-подозрение: {ai_conf}%"
    )

    kb = InlineKeyboardMarkup([[
        InlineKeyboardButton("✅ Принять", callback_data=f"{CB_ADM_PREFIX}yes_{report_id}"),
        InlineKeyboardButton("❌ Отклонить", callback_data=f"{CB_ADM_PREFIX}no_{report_id}"),
    ]])

    for aid in ADMIN_IDS:
        try:
            with open(data["photo_path"], "rb") as ph:
                await bot.send_photo(chat_id=aid, photo=ph, caption=text, reply_markup=kb)
        except Exception as e:
            print(f"send_to_admin error: {e}")


async def cb_admin(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()

    parts = q.data.split("_")
    if len(parts) != 3:
        return

    action = parts[1]
    rid = int(parts[2])

    report = await get_report(rid)
    if not report:
        await q.edit_message_caption("❌ Заявка не найдена")
        return

    if action == "yes":
        district = report.get("district")
        if district and district in DISTRICT_HEADS:
            dd = {
                "photo_path": report["photo_path"],
                "latitude": report["latitude"],
                "longitude": report["longitude"],
                "address": report["address"],
                "classification": {"confidence": report["confidence"]},
                "username": report.get("username"),
            }
            await send_to_head(context.bot, rid, dd, district)
            await update_report_status(rid, "confirmed", district)
            await q.edit_message_caption(f"✅ #{rid} подтверждено и отправлено главе")
        else:
            await update_report_status(rid, "confirmed")
            await q.edit_message_caption(f"✅ #{rid} подтверждено (район не определён)")
    else:
        await update_report_status(rid, "rejected")
        await q.edit_message_caption(f"❌ #{rid} отклонено")


async def post_init(app: Application):
    print("🔄 Инициализация БД...")
    await init_database()
    print("✅ БД готова")


async def unknown_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    await update.message.reply_text("Выберите действие кнопками 👇", reply_markup=menu(user.id))


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE):
    print(f"❌ Ошибка: {context.error}")


def main():
    print("\n🚀 Запуск...")
    if not BOT_TOKEN or len(BOT_TOKEN) < 30:
        print("❌ Токен не настроен")
        return

    app = Application.builder().token(BOT_TOKEN).build()
    app.add_error_handler(error_handler)

    conv = ConversationHandler(
        entry_points=[
            MessageHandler(filters.Regex(BTN_SEND_PHOTO), btn_send_photo),
            MessageHandler(filters.PHOTO, handle_photo),
            MessageHandler(filters.Document.IMAGE, handle_document_image),
            CommandHandler("report", btn_send_photo),
        ],
        states={
            WAITING_PHOTO: [
                MessageHandler(filters.PHOTO, handle_photo),
                MessageHandler(filters.Document.IMAGE, handle_document_image),
                MessageHandler(filters.Regex(BTN_CANCEL), btn_cancel),
            ],
            WAITING_LOCATION: [
                MessageHandler(filters.LOCATION, handle_location),
                CallbackQueryHandler(cb_choose_district, pattern=r"^(district_.*|send_location)$"),
                MessageHandler(filters.Regex(BTN_CANCEL), btn_cancel),
            ],
            WAITING_CONFIRMATION: [
                CallbackQueryHandler(cb_confirm, pattern=r"^(confirm_report|cancel|show_exif)$"),
            ],
        },
        fallbacks=[
            CommandHandler("cancel", btn_cancel),
            MessageHandler(filters.Regex(BTN_CANCEL), btn_cancel),
        ],
        allow_reentry=True,
        per_message=False,
    )

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("pending", cmd_pending))
    app.add_handler(conv)

    app.add_handler(MessageHandler(filters.Regex(BTN_MY_REPORTS), btn_reports))
    app.add_handler(MessageHandler(filters.Regex(BTN_HELP), btn_help))
    app.add_handler(MessageHandler(filters.Regex(BTN_ADMIN), btn_admin_panel))

    app.add_handler(CallbackQueryHandler(cb_admin, pattern=r"^adm_"))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, unknown_text))

    async def run():
        await app.initialize()
        print("🔄 Инициализация БД...")
        await init_database()
        print("✅ БД готова")
        await app.start()
        await app.updater.start_polling(allowed_updates=Update.ALL_TYPES)
        print("🤖 Бот работает... (Ctrl+C)\n")
        try:
            while True:
                await asyncio.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            await app.updater.stop()
            await app.stop()
            await app.shutdown()

    asyncio.run(run())


if __name__ == "__main__":
    main()