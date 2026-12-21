"""Small original display sprites and masks from locally supplied training frames."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Contours in the bottom-right 160 x 120 crop. Locate by demo and tick so shuffling
# or replacing the clip cache cannot silently change the foreground.
SOURCE = '4b07791e9bd080681b8f5445c7a1426718ed753b02cff3a246c6aa2457bf3115'
MASKS = [
    (
        17149,
        'be9bfb8d497a2678',
        [
            (28, 120),
            (41, 93),
            (45, 77),
            (47, 58),
            (51, 53),
            (54, 45),
            (46, 41),
            (46, 25),
            (51, 25),
            (51, 34),
            (56, 35),
            (57, 30),
            (64, 33),
            (72, 37),
            (91, 39),
            (93, 42),
            (90, 43),
            (91, 47),
            (116, 60),
            (123, 62),
            (160, 80),
            (160, 120),
        ],
    ),
    (
        80363,
        'f6658809b5ff34bb',
        [
            (1, 120),
            (22, 94),
            (38, 70),
            (43, 64),
            (48, 47),
            (43, 39),
            (44, 22),
            (49, 22),
            (49, 33),
            (53, 28),
            (68, 32),
            (82, 33),
            (82, 36),
            (79, 37),
            (81, 41),
            (100, 49),
            (115, 55),
            (135, 66),
            (138, 73),
            (146, 78),
            (160, 101),
            (160, 120),
        ],
    ),
    (
        6597,
        '059e5ed93dade676',
        [
            (34, 120),
            (42, 111),
            (42, 88),
            (47, 81),
            (53, 79),
            (52, 72),
            (54, 65),
            (58, 60),
            (64, 60),
            (54, 47),
            (54, 38),
            (58, 35),
            (64, 36),
            (93, 50),
            (98, 56),
            (99, 62),
            (110, 69),
            (116, 79),
            (126, 106),
            (135, 120),
        ],
    ),
    (
        111384,
        '81624aae6e3005f3',
        [
            (131, 120),
            (112, 104),
            (93, 95),
            (68, 81),
            (46, 71),
            (46, 62),
            (52, 47),
            (45, 40),
            (49, 35),
            (72, 34),
            (107, 39),
            (114, 46),
            (122, 66),
            (134, 78),
            (152, 89),
            (160, 98),
            (160, 120),
        ],
    ),
]


def foregrounds(root):
    folder = Path(root) / 'paired_dust'
    train = json.loads((folder / 'train/clips.json').read_text())
    if any(entry[0][0] == SOURCE for entry in json.loads((folder / 'dev/clips.json').read_text())):
        raise ValueError('foreground source is in the evaluation split')
    rgb = np.load(folder / 'train/rgb.npy', mmap_mode='r')
    result = []
    for tick, digest, points in MASKS:
        (idx,) = [
            i
            for i, (key, _) in enumerate(train)
            if key[:2] == [SOURCE, tick] and hashlib.sha256(rgb[i, 0]).hexdigest().startswith(digest)
        ]
        crop = rgb[idx, 0, 120:, 160:].copy()
        # Exclude original captions and HUD. Continue dark sleeve texture under
        # the new display, never import recorded status or player names.
        crop[60:68, 117:] = crop[68:76, 117:]
        crop[86:94, 122:] = crop[78:86, 122:]
        for row in range(100, 120):
            crop[row] = crop[99, np.maximum(0, np.arange(160) - (row - 99))] * (1.0 - 0.015 * (row - 99))
        mask = Image.new('L', (640, 480))
        ImageDraw.Draw(mask).polygon([(x * 4, y * 4) for x, y in points], fill=255)
        alpha = np.asarray(mask.resize((160, 120), Image.Resampling.BOX))
        result.append(np.pad(np.dstack((crop, alpha)), ((0, 0), (160, 0), (0, 0))))
    (idx,) = [
        i
        for i, (key, _) in enumerate(train)
        if key[:2] == [SOURCE, 38888] and hashlib.sha256(rgb[i, 0]).hexdigest().startswith('5d994e15bf1de8c5')
    ]
    hands = rgb[idx, 0, 110:].copy()
    hands[97:105, 285:] = hands[89:97, 285:]
    hands[106:] = hands[105] * np.linspace(0.95, 0.5, 24)[:, None, None]
    mask = Image.new('L', (1280, 520))
    for outline in (
        [
            (0, 127),
            (64, 108),
            (87, 97),
            (110, 76),
            (117, 75),
            (130, 71),
            (135, 75),
            (143, 72),
            (150, 80),
            (155, 82),
            (134, 104),
            (146, 101),
            (151, 103),
            (134, 119),
            (104, 130),
            (0, 130),
        ],
        [
            (149, 40),
            (168, 40),
            (182, 44),
            (218, 60),
            (227, 67),
            (232, 60),
            (238, 64),
            (259, 60),
            (277, 65),
            (291, 78),
            (292, 98),
            (316, 130),
            (253, 130),
            (228, 102),
            (226, 87),
            (222, 87),
            (227, 78),
            (208, 68),
        ],
    ):
        ImageDraw.Draw(mask).polygon([(x * 4, y * 4) for x, y in outline], fill=255)
    result.append(np.dstack((hands, np.asarray(mask.resize((320, 130), Image.Resampling.BOX))))[10:])
    return np.stack(result)


COLORS = ((255, 211, 113), (168, 213, 252))
DIGITS = (
    '75557',
    '26227',
    '71747',
    '71717',
    '55711',
    '74717',
    '74757',
    '71111',
    '75757',
    '75717',
    '02020',
    '27572',
)


def digits(image, x, y, value, color):
    for i, c in enumerate(str(value)):
        left = x + i * 5
        for j, row in enumerate(DIGITS['0123456789:$'.index(c)]):
            for k in range(3):
                if int(row) & (4 >> k):
                    image[y + j + 1, left + k + 1] = (8, 10, 14, 145)
                    image[y + j, left + k] = (*color, 250)


def deathmatch_display():
    """Approximate the private client's compact top strip and bottom vitals at 320x240."""
    output = np.zeros((2,240,320,4), np.uint8)
    for side, tint in enumerate(COLORS):
        image = Image.new("RGBA", (320,240))
        draw = ImageDraw.Draw(image)
        draw.rectangle((150,0,169,8), (14,16,19,206))
        # The client shows twenty small tiles even when the roster has 24 players.
        # Draw abstract icons. No opponent identities or scoreboard features.
        for j in range(20):
            x = 70 + 9*j
            color = COLORS[(j//10 + (j in (0,12,16)))%2]
            draw.rectangle((x,9,x+8,17), (25,29,34,170), (*color,148))
            draw.ellipse((x+3,10,x+5,13), (*color,122))
            draw.rectangle((x+2,14,x+6,16), (*color,95))
            draw.rectangle((x+2,19,x+5,20), (240,240,229,110))
        draw.line((110,228,210,228), (*tint,90))
        draw.ellipse((153,222,166,235), (42,49,60,158), (*tint,200))
        draw.polygon([(155,227),(159,224),(164,227),(160,233)], (*tint,193))
        draw.line((159,120,161,120), (32,225,85,195))
        draw.line((160,119,160,121), (32,225,85,195))
        output[side] = np.asarray(image)
    return output


def displays():
    """Two sides and six possible public alive counts per team."""
    result = np.zeros((2, 6, 6, 240, 320, 4), np.uint8)
    for side, tint in enumerate(COLORS):
        canvas = Image.new('RGBA', (320, 240))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((149, 0, 170, 16), (20, 22, 25, 196))
        draw.line((160, 8, 160, 16), (244, 242, 219, 83))
        for x in (109, 210):
            draw.line((x, 221, x, 236), (*tint, 160))
        draw.ellipse((153, 222, 166, 235), (42, 49, 60, 225), (*tint, 200))
        draw.polygon([(155, 227), (159, 224), (164, 227), (160, 233)], (*tint, 193))
        draw.line((157, 227, 162, 227), (37, 47, 63, 230))
        draw.line((159, 120, 161, 120), (32, 225, 85, 195))
        draw.point((160, 119), (32, 225, 85, 195))
        draw.point((160, 121), (32, 225, 85, 195))
        # Generic inventory marks and a small nameplate, no inferred equipment.
        for x, y, w in [(293, 177, 20), (301, 194, 12), (300, 211, 13), (113, 229, 14)]:
            draw.rectangle((x, y, x + w, y + 1), (*tint, 192))
            if x > 200:
                draw.line((x + 7, y + 1, x + 6, y + 3), (*tint, 190))
        img = np.array(canvas)
        for y in range(219, 240):
            opacity = int(130 * min(1, (y - 219) / 6, (240 - y) / 5))
            img[y, (img[y, :, 3] == 0) & (np.arange(320) < 264)] = (17, 19, 24, opacity)
        result[side] = img
        for a, b in np.ndindex(6, 6):
            row = result[side, a, b]
            for i, alive in enumerate((a, b)):
                color = COLORS[1 - i]
                digits(row, 153 + 11 * i, 10, alive, color)
                for j in range(5):
                    x = 79 + 14 * j + 92 * i
                    row[:17, x : x + 12] = (15, 18, 24, 160 if j < alive else 83)
                    row[1, x : x + 12] = (*color, 210)
                    if j >= alive:
                        continue
                    # Distinct geometric portraits, with no identities or team telemetry.
                    swatch = [(22, 97, 82), (158, 63, 66), (45, 83, 145), (180, 135, 31), (104, 50, 112)][
                        (j + 3 * i) % 5
                    ]
                    row[3:13, x + 1 : x + 11] = (*swatch, 225)
                    row[5:9, x + 4 : x + 8] = (*color, 155)
                    row[9:12, x + 3 : x + 9] = (30, 32, 37, 170)
                    row[14:16, x + 1 : x + 11] = (*color, 215)
                    for k in range(16, 39):
                        row[k, x : x + 12] = (13, 17, 21, 140 - 6 * (k - 16))
                    row[20:22, x + 2 : x + 10] = (237, 233, 215, 198)
                    row[24:27, x + 2 : x + 10 : 3] = (227, 229, 235, 152)
    return result


def numbers():
    values = np.zeros((2, 4, 322, 12, 32, 4), np.uint8)
    for side, color in enumerate(COLORS):
        for v in range(321):
            digits(values[side, 0, v], 2, 3, v, color)
            digits(values[side, 1, v], 1, 3, f'{v//60}:{v%60:02}', (255, 255, 255))
            digits(values[side, 2, v], 2, 3, f'${v*50}', color)
            digits(values[side, 3, v], 2, 3, v, color)
            values[side, 3, v, 10, 2 : 2 + min(v, 100) // 5] = (*color, 240)
    return values

# These training-only RGB masks match the demo categories. Indices are cache
# locators, the frame digests protect against an accidental reorder or split change.
ITEM_MASKS = [
    (235, '7e7703a37d85f14c', [(26,120),(37,94),(34,89),(41,79),(42,55),(46,50),(35,42),
        (37,39),(48,47),(43,38),(46,34),(30,22),(33,18),(63,37),(70,36),(69,33),
        (58,29),(54,22),(56,15),(60,11),(70,10),(81,16),(81,5),(94,5),(95,19),(107,21),
        (137,28),(144,33),(147,42),(144,50),(138,54),(127,54),(99,41),(99,47),(110,56),
        (110,61),(123,68),(124,79),(135,80),(143,84),(146,91),(140,91),(160,110),(160,120)],
        [(82,35),(86,36),(86,44),(82,41)]),
    (28, 'f9086d3888c492fb', [(4,120),(19,96),(35,77),(41,57),(48,38),(54,33),(53,18),
        (65,18),(65,21),(61,22),(61,29),(84,40),(85,44),(113,56),(111,52),(116,37),
        (122,34),(134,34),(136,41),(136,62),(147,67),(146,70),(160,79),(160,120),
        (78,120),(79,80),(69,120)], []),
    (38, 'db692c3d253fa431', [(12,120),(40,81),(45,60),(50,44),(37,36),(36,31),(40,28),
        (52,35),(54,22),(57,22),(61,35),(80,44),(81,35),(86,34),(121,39),(127,43),
        (136,73),(148,74),(153,80),(149,90),(160,100),(160,120)],
        [(86,37),(108,45),(115,57),(109,60),(87,49)]),
    (75, 'd01f2cc4f2b39946', [(19,120),(47,81),(50,63),(56,51),(40,42),(41,39),(49,45),
        (49,32),(37,25),(39,22),(65,36),(74,39),(75,34),(63,28),(59,21),(61,16),
        (69,13),(83,17),(83,11),(98,11),(98,19),(109,20),(134,27),(143,32),(146,43),
        (142,50),(130,54),(107,45),(107,53),(117,57),(128,76),(160,111),(160,120)], []),
]


def mesh_foregrounds(root):
    folder = Path(root)/'paired_dust'
    train = json.loads((folder/'train/clips.json').read_text())
    dev = {entry[0][0] for entry in json.loads((folder/'dev/clips.json').read_text())}
    if dev.intersection(entry[0][0] for entry in train):
        raise ValueError('foreground split overlap')
    rgb = np.load(folder/'train/rgb.npy', mmap_mode='r')
    original = foregrounds(root)
    # Index zero is deliberately transparent for unsupported items.
    result = [np.zeros_like(original[0]), *original[2:]]
    for idx, digest, contour, hole in ITEM_MASKS:
        frame = rgb[idx,24]
        if not hashlib.sha256(frame).hexdigest().startswith(digest):
            raise ValueError(f'foreground frame changed at {idx}')
        crop = frame[120:,160:].copy()
        # Remove HUD text and extend sleeve material under the status display.
        for start,end in ((54,59),(62,67),(71,78),(88,94)):
            crop[start:end,113:] = crop[start-1,113:]
        for row in range(100,120):
            crop[row] = crop[99,np.maximum(0,np.arange(160)-(row-99))]*(1.-.016*(row-99))
        mask = Image.new('L',(640,480))
        for poly,value in [(contour,255),(hole,0)]:
            if poly:
                ImageDraw.Draw(mask).polygon([(x*4,y*4) for x,y in poly],fill=value)
        alpha = np.asarray(mask.resize((160,120), Image.Resampling.BOX))
        result.append(np.pad(np.dstack((crop,alpha)),((0,0),(160,0),(0,0))))
    result.insert(5,original[0])
    return np.stack(result)
