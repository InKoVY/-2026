import exifread
import re
from datetime import datetime
from PIL import Image

from geopy.geocoders import Nominatim
from geopy.distance import geodesic

from config import DISTRICT_BOUNDARIES, DISTRICT_HEADS



# БАЗОВЫЕ GPS / АДРЕС / РАЙОН


def _convert_to_degrees(value) -> float:
    """
    Конвертирует EXIF GPS в десятичные координаты.
    """
    d = float(value.values[0].num) / float(value.values[0].den)
    m = float(value.values[1].num) / float(value.values[1].den)
    s = float(value.values[2].num) / float(value.values[2].den)
    return d + (m / 60.0) + (s / 3600.0)


def extract_gps_from_photo(photo_path: str) -> tuple:
    """
    Извлекает GPS-координаты из EXIF.
    """
    try:
        with open(photo_path, 'rb') as f:
            tags = exifread.process_file(f, details=False)

        gps_latitude = tags.get('GPS GPSLatitude')
        gps_latitude_ref = tags.get('GPS GPSLatitudeRef')
        gps_longitude = tags.get('GPS GPSLongitude')
        gps_longitude_ref = tags.get('GPS GPSLongitudeRef')

        if not all([gps_latitude, gps_latitude_ref, gps_longitude, gps_longitude_ref]):
            return None, None

        lat = _convert_to_degrees(gps_latitude)
        lon = _convert_to_degrees(gps_longitude)

        if gps_latitude_ref.values[0] == 'S':
            lat = -lat
        if gps_longitude_ref.values[0] == 'W':
            lon = -lon

        return lat, lon

    except Exception as e:
        print(f"   ❌ Ошибка EXIF GPS: {e}")
        return None, None


def _parse_xmp_gps(xmp_text: str):


    # прямые десятичные координаты
    patterns = [
        ("GPano:PoseLatitude", "GPano:PoseLongitude"),
        ("drone-dji:GpsLatitude", "drone-dji:GpsLongitude"),
        ("Latitude", "Longitude"),
    ]

    for lat_key, lon_key in patterns:
        mlat = re.search(rf'{re.escape(lat_key)}="(-?\d+(?:\.\d+)?)"', xmp_text)
        mlon = re.search(rf'{re.escape(lon_key)}="(-?\d+(?:\.\d+)?)"', xmp_text)
        if mlat and mlon:
            return float(mlat.group(1)), float(mlon.group(1))

    mlat = re.search(r'exif:GPSLatitude="([^"]+)"', xmp_text)
    mlon = re.search(r'exif:GPSLongitude="([^"]+)"', xmp_text)

    if not (mlat and mlon):
        return None, None

    def parse_dms(s: str):
        s = s.replace(" ", "")
        ref = s[-1].upper()
        nums = s[:-1].split(",")
        nums = [n for n in nums if n]
        if len(nums) == 2:
            d, m = nums
            sec = 0
        elif len(nums) >= 3:
            d, m, sec = nums[:3]
        else:
            return None
        return float(d), float(m), float(sec), ref

    lat_dms = parse_dms(mlat.group(1))
    lon_dms = parse_dms(mlon.group(1))

    if not lat_dms or not lon_dms:
        return None, None

    def dms_to_decimal(d, m, s, ref):
        dec = d + m / 60.0 + s / 3600.0
        if ref in ("S", "W"):
            dec = -dec
        return dec

    lat = dms_to_decimal(*lat_dms)
    lon = dms_to_decimal(*lon_dms)

    return lat, lon


def extract_location_from_metadata(photo_path: str) -> dict:
    # 1. EXIF GPS
    lat, lon = extract_gps_from_photo(photo_path)
    if lat and lon:
        return {
            "found": True,
            "latitude": lat,
            "longitude": lon,
            "source": "exif",
        }

    # 2. XMP GPS
    try:
        with open(photo_path, "rb") as f:
            blob = f.read()

        start = blob.find(b"<x:xmpmeta")
        end = blob.find(b"</x:xmpmeta>")

        if start != -1 and end != -1:
            xmp = blob[start:end + len(b"</x:xmpmeta>")].decode("utf-8", errors="ignore")
            xlat, xlon = _parse_xmp_gps(xmp)
            if xlat is not None and xlon is not None:
                return {
                    "found": True,
                    "latitude": xlat,
                    "longitude": xlon,
                    "source": "xmp",
                }

    except Exception as e:
        print(f"   ⚠️ Ошибка чтения XMP: {e}")

    return {
        "found": False,
        "latitude": None,
        "longitude": None,
        "source": None,
    }


async def get_address_from_coords(latitude: float, longitude: float) -> str:
    """
    Обратное геокодирование: координаты -> адрес.
    """
    try:
        geolocator = Nominatim(user_agent="garbage_detection_bot")
        location = geolocator.reverse(f"{latitude}, {longitude}", language='ru', timeout=15)
        if location:
            return location.address
        return "Адрес не определён"
    except Exception as e:
        print(f"   ❌ Ошибка reverse geocode: {e}")
        return "Адрес не определён"


def determine_district(latitude: float, longitude: float) -> str:
    """
    находит ближайший район.
    """
    user_point = (latitude, longitude)

    matching_districts = []
    for district_key, bounds in DISTRICT_BOUNDARIES.items():
        center = (bounds['center_lat'], bounds['center_lon'])
        radius = bounds['radius_km']
        distance = geodesic(user_point, center).kilometers
        if distance <= radius:
            matching_districts.append({
                'key': district_key,
                'distance': distance
            })

    if matching_districts:
        closest = min(matching_districts, key=lambda x: x['distance'])
        return closest['key']

    return None


def determine_district_strict(latitude: float, longitude: float):
    """
    район определяется только если точка попала В радиус района.
    Иначе None.
    """
    point = (latitude, longitude)
    for key, b in DISTRICT_BOUNDARIES.items():
        center = (b["center_lat"], b["center_lon"])
        radius = b["radius_km"]
        dist_km = geodesic(point, center).kilometers
        if dist_km <= radius:
            return key
    return None


def format_location_info(latitude: float, longitude: float, address: str, district: str) -> str:
    district_name = DISTRICT_HEADS.get(district, {}).get('name', 'Неизвестный район')
    return (
        f"📍 Координаты: {latitude:.6f}, {longitude:.6f}\n"
        f"🏠 Адрес: {address}\n"
        f"🏘 Район: {district_name}\n"
        f"🗺 https://www.google.com/maps?q={latitude},{longitude}"
    )



# EXIF — ПОЛНЫЙ АНАЛИЗ


def analyze_exif_full(photo_path: str) -> dict:
    """
    Полный анализ EXIF-данных.
    """
    result = {
        'has_exif': False,
        'gps': None,
        'datetime': None,
        'camera': {},
        'settings': {},
        'image': {},
        'authenticity': {
            'is_edited': False,
            'editor': None,
            'suspicion_level': 0.0,
            'reasons': []
        }
    }

    try:
        with open(photo_path, 'rb') as f:
            tags = exifread.process_file(f, details=True)

        if not tags:
            return result

        result['has_exif'] = True

        # GPS
        gps_lat = tags.get('GPS GPSLatitude')
        gps_lat_ref = tags.get('GPS GPSLatitudeRef')
        gps_lon = tags.get('GPS GPSLongitude')
        gps_lon_ref = tags.get('GPS GPSLongitudeRef')

        if all([gps_lat, gps_lat_ref, gps_lon, gps_lon_ref]):
            lat = _convert_to_degrees(gps_lat)
            lon = _convert_to_degrees(gps_lon)

            if gps_lat_ref.values[0] == 'S':
                lat = -lat
            if gps_lon_ref.values[0] == 'W':
                lon = -lon

            result['gps'] = {'latitude': lat, 'longitude': lon}

        # Дата
        dt_original = tags.get('EXIF DateTimeOriginal')
        if dt_original:
            try:
                dt_str = str(dt_original.values)
                dt = datetime.strptime(dt_str, '%Y:%m:%d %H:%M:%S')
                result['datetime'] = dt.strftime('%Y-%m-%d %H:%M:%S')
            except:
                result['datetime'] = str(dt_original.values)

        # Камера
        make = tags.get('Image Make')
        model = tags.get('Image Model')
        software = tags.get('Image Software')

        if make:
            result['camera']['make'] = str(make.values).strip()
        if model:
            result['camera']['model'] = str(model.values).strip()
        if software:
            result['camera']['software'] = str(software.values).strip()

        # Параметры
        iso = tags.get('EXIF ISOSpeedRatings')
        if iso:
            try:
                result['settings']['iso'] = int(str(iso.values))
            except:
                pass

        f_number = tags.get('EXIF FNumber')
        if f_number:
            try:
                num = f_number.values[0].num
                den = f_number.values[0].den
                result['settings']['aperture'] = f"f/{num/den:.1f}"
            except:
                pass

        exposure_time = tags.get('EXIF ExposureTime')
        if exposure_time:
            try:
                num = exposure_time.values[0].num
                den = exposure_time.values[0].den
                if num == 1:
                    result['settings']['shutter_speed'] = f"1/{den}"
                else:
                    result['settings']['shutter_speed'] = f"{num}/{den}"
            except:
                pass

        focal_length = tags.get('EXIF FocalLength')
        if focal_length:
            try:
                num = focal_length.values[0].num
                den = focal_length.values[0].den
                result['settings']['focal_length'] = f"{num/den:.0f}mm"
            except:
                pass

        flash = tags.get('EXIF Flash')
        if flash:
            flash_val = str(flash.values)
            result['settings']['flash'] = 'Off' if 'No' in flash_val or 'Off' in flash_val else 'On'

        # Размеры
        width = tags.get('EXIF ExifImageWidth') or tags.get('Image ImageWidth')
        height = tags.get('EXIF ExifImageLength') or tags.get('Image ImageLength')

        if width:
            try:
                result['image']['width'] = int(str(width.values))
            except:
                pass
        if height:
            try:
                result['image']['height'] = int(str(height.values))
            except:
                pass

        if result['image'].get('width') and result['image'].get('height'):
            w = result['image']['width']
            h = result['image']['height']
            mp = (w * h) / 1_000_000
            result['image']['resolution'] = f"{mp:.1f} MP"

        orientation = tags.get('Image Orientation')
        if orientation:
            result['image']['orientation'] = str(orientation.values)

        result['authenticity'] = check_photo_authenticity(tags, result)

        return result

    except Exception as e:
        print(f"   ❌ analyze_exif_full error: {e}")
        return result


def check_photo_authenticity(tags: dict, exif_data: dict) -> dict:
    result = {
        'is_edited': False,
        'editor': None,
        'suspicion_level': 0.0,
        'reasons': []
    }

    suspicion_score = 0.0
    reasons = []

    software = exif_data.get('camera', {}).get('software', '')
    editing_software = [
        'Adobe Photoshop',
        'GIMP',
        'Lightroom',
        'Affinity Photo',
        'Snapseed',
        'VSCO',
        'PicsArt',
        'Canva'
    ]

    for editor in editing_software:
        if editor.lower() in software.lower():
            result['is_edited'] = True
            result['editor'] = editor
            suspicion_score += 0.5
            reasons.append(f"Обработано в {editor}")
            break

    if not exif_data.get('camera', {}).get('make'):
        suspicion_score += 0.2
        reasons.append("Нет данных производителя камеры")

    if not exif_data.get('camera', {}).get('model'):
        suspicion_score += 0.2
        reasons.append("Нет модели камеры")

    width = exif_data.get('image', {}).get('width', 0)
    height = exif_data.get('image', {}).get('height', 0)

    if width > 0 and height > 0:
        aspect_ratio = width / height
        if 0.99 < aspect_ratio < 1.01 and width >= 1000:
            suspicion_score += 0.15
            reasons.append(f"Квадратное изображение {width}×{height}")

    if exif_data.get('camera', {}).get('make') and not exif_data.get('gps'):
        suspicion_score += 0.05
        reasons.append("Нет GPS (отключён или удалён)")

    if not exif_data.get('datetime'):
        suspicion_score += 0.1
        reasons.append("Нет даты съёмки")

    settings = exif_data.get('settings', {})
    if not settings or len(settings) < 2:
        suspicion_score += 0.1
        reasons.append("Мало параметров съёмки")

    result['suspicion_level'] = min(suspicion_score, 1.0)
    result['reasons'] = reasons

    return result


def format_exif_report(exif_data: dict) -> str:
    if not exif_data['has_exif']:
        return "📋 EXIF: Отсутствует"

    lines = ["📋 EXIF-ДАННЫЕ", "━━━━━━━━━━━━━━━━━━━━━"]

    gps = exif_data.get('gps')
    if gps:
        lines.append("\n📍 GPS:")
        lines.append(f"   {gps['latitude']:.6f}, {gps['longitude']:.6f}")
    else:
        lines.append("\n📍 GPS: Нет данных")

    dt = exif_data.get('datetime')
    if dt:
        lines.append("\n📅 Дата съёмки:")
        lines.append(f"   {dt}")

    camera = exif_data.get('camera', {})
    if camera:
        lines.append("\n📷 Камера:")
        if camera.get('make'):
            lines.append(f"   {camera['make']}")
        if camera.get('model'):
            lines.append(f"   {camera['model']}")
        if camera.get('software'):
            lines.append(f"   ПО: {camera['software']}")

    settings = exif_data.get('settings', {})
    if settings:
        lines.append("\n⚙️ Параметры:")
        if settings.get('iso'):
            lines.append(f"   ISO {settings['iso']}")
        if settings.get('aperture'):
            lines.append(f"   {settings['aperture']}")
        if settings.get('shutter_speed'):
            lines.append(f"   {settings['shutter_speed']}s")
        if settings.get('focal_length'):
            lines.append(f"   {settings['focal_length']}")
        if settings.get('flash'):
            lines.append(f"   Вспышка: {settings['flash']}")

    image = exif_data.get('image', {})
    if image:
        lines.append("\n🖼 Изображение:")
        if image.get('resolution'):
            lines.append(f"   {image['resolution']}")
        if image.get('width') and image.get('height'):
            lines.append(f"   {image['width']}×{image['height']} px")
        if image.get('orientation'):
            lines.append(f"   {image['orientation']}")

    auth = exif_data.get('authenticity', {})
    if auth.get('suspicion_level', 0) > 0:
        lines.append("\n⚠️ Подлинность:")
        level = auth['suspicion_level']
        if level < 0.3:
            lines.append(f"   🟢 Подозрений нет ({int(level*100)}%)")
        elif level < 0.6:
            lines.append(f"   🟡 Небольшие подозрения ({int(level*100)}%)")
        else:
            lines.append(f"   🔴 Высокий уровень подозрений ({int(level*100)}%)")

        if auth.get('is_edited'):
            lines.append(f"   Редактор: {auth['editor']}")

        if auth.get('reasons'):
            for reason in auth['reasons'][:3]:
                lines.append(f"   • {reason}")

    return '\n'.join(lines)


def get_exif_summary(exif_data: dict) -> str:
    if not exif_data['has_exif']:
        return "📋 EXIF: ❌ Отсутствует"

    lines = []

    camera = exif_data.get('camera', {})
    if camera.get('model'):
        lines.append(f"📷 {camera['model']}")
    elif camera.get('make'):
        lines.append(f"📷 {camera['make']}")

    dt = exif_data.get('datetime')
    if dt:
        lines.append(f"📅 {dt[:16]}")

    if exif_data.get('gps'):
        lines.append("📍 GPS: ✅")
    else:
        lines.append("📍 GPS: ❌")

    auth = exif_data.get('authenticity', {})
    level = auth.get('suspicion_level', 0)

    if level < 0.3:
        lines.append("🟢 Подлинность: OK")
    elif level < 0.6:
        lines.append("🟡 Подлинность: Сомнительно")
    else:
        lines.append("🔴 Подлинность: Подозрение")

    if auth.get('is_edited'):
        lines.append(f"✏️ Редактор: {auth['editor']}")

    return '\n'.join(lines)


# OCR / АДРЕСА / ГЕОКОДИНГ


def ocr_extract_text(image_path: str) -> str:
    try:
        import pytesseract
        img = Image.open(image_path).convert("RGB")

        try:
            text = pytesseract.image_to_string(img, lang="rus+eng")
        except Exception:
            text = pytesseract.image_to_string(img, lang="eng")

        return (text or "").strip()
    except Exception as e:
        print(f"   ⚠️ OCR error: {e}")
        return ""


def find_address_candidates(text: str) -> list[str]:
    """
    Ищет в тексте куски, похожие на адрес.
    """
    if not text:
        return []

    patterns = [
        r"(?:ул\.?|улица)\s+[А-Яа-яЁё\-\s]{3,}\s*\d{1,4}",
        r"(?:пр-т|проспект)\s+[А-Яа-яЁё\-\s]{3,}\s*\d{0,4}",
        r"(?:пер\.?|переулок)\s+[А-Яа-яЁё\-\s]{3,}\s*\d{0,4}",
        r"(?:пл\.?|площадь)\s+[А-Яа-яЁё\-\s]{3,}",
        r"(?:д\.?|дом)\s*\d{1,4}[А-Яа-я]?(?:\s*к\s*\d+)?",
    ]

    found = []
    for pat in patterns:
        found += re.findall(pat, text, flags=re.IGNORECASE)

    cleaned = []
    for s in found:
        s = re.sub(r"\s+", " ", s).strip(" ,.;:-")
        if len(s) >= 4:
            cleaned.append(s)

    return list(dict.fromkeys(cleaned))


def geocode_sync(query: str) -> Optional[dict]:
    """
    Геокодинг текстового адреса в координаты.
    """
    try:
        geolocator = Nominatim(user_agent="garbage_detection_bot")
        loc = geolocator.geocode(query, language="ru", timeout=15)
        if not loc:
            return None

        return {
            "latitude": float(loc.latitude),
            "longitude": float(loc.longitude),
            "address": loc.address,
        }
    except Exception as e:
        print(f"   ⚠️ geocode error: {e}")
        return None


async def detect_location_by_ocr(image_path: str, city: Optional[str] = None) -> dict:
    """
    Пробует определить место по тексту на фото
    """
    import asyncio

    text = await asyncio.to_thread(ocr_extract_text, image_path)
    candidates = find_address_candidates(text)

    for cand in candidates:
        query = f"{cand}, {city}" if city else cand
        geo = await asyncio.to_thread(geocode_sync, query)

        if geo:
            return {
                "found": True,
                "method": "ocr",
                "latitude": geo["latitude"],
                "longitude": geo["longitude"],
                "address": geo["address"],
                "confidence": 0.7,
                "ocr_text": text[:300],
                "candidates": candidates[:5],
            }

    return {
        "found": False,
        "method": None,
        "latitude": None,
        "longitude": None,
        "address": None,
        "confidence": 0.0,
        "ocr_text": text[:300] if text else "",
        "candidates": candidates[:5],
    }