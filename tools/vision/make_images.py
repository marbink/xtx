#!/usr/bin/env python3
"""Draws the generated images of the vision test (tools/vision/README.md). The images are in git: run this only to change them.
Needs Pillow 11.3.0 (its built-in font, no font file of the system).   usage: make_images.py OUTDIR"""
import random
import sys
from PIL import Image, ImageDraw, ImageFont

OUT = sys.argv[1]
F = lambda size: ImageFont.load_default(size)
RED, BLUE, GREEN, YELLOW, PURPLE, ORANGE = "#d62728", "#1f5fbf", "#2a9d3a", "#f2c40f", "#8e44ad", "#ff8c1a"


def new(w, h, bg="white"):
    im = Image.new("RGB", (w, h), bg)
    return im, ImageDraw.Draw(im)


def save(im, name):
    im.save(f"{OUT}/{name}.png", optimize=True)


def icon():
    im, d = new(160, 160, "#1f5fbf")
    d.polygon([(80, 20), (140, 130), (20, 130)], fill=YELLOW)
    d.rectangle((74, 60, 86, 98), fill="black")
    d.ellipse((73, 106, 87, 120), fill="black")
    save(im, "icon")


def shapes():
    im, d = new(640, 480, "#f4f4f4")
    for x, y in ((90, 90), (250, 80), (420, 100)):
        d.ellipse((x - 40, y - 40, x + 40, y + 40), fill=RED)
    for x, y in ((80, 240), (560, 90)):
        d.rectangle((x - 40, y - 40, x + 40, y + 40), fill=BLUE)
    for x, y in ((230, 250), (350, 250), (470, 250), (580, 250)):
        d.polygon([(x, y - 45), (x + 45, y + 40), (x - 45, y + 40)], fill=GREEN)
    d.rectangle((60, 380, 330, 430), fill=PURPLE)
    d.ellipse((460, 350, 580, 450), outline="black", width=6)
    d.text((520, 400), "7", font=F(56), fill=ORANGE, anchor="mm")
    save(im, "shapes")


def chart():
    im, d = new(832, 608)
    d.text((416, 30), "Boats repaired per month, 2025", font=F(28), fill="black", anchor="mm")
    v = [("Jan", 42), ("Feb", 35), ("Mar", 58), ("Apr", 71), ("May", 64), ("Jun", 90), ("Jul", 83), ("Aug", 27)]
    x0, y0, h = 80, 540, 440
    for t in range(0, 101, 20):
        y = y0 - h * t / 100
        d.line((x0, y, 800, y), fill="#cccccc")
        d.text((x0 - 10, y), str(t), font=F(18), fill="black", anchor="rm")
    for i, (m, n) in enumerate(v):
        x = x0 + 20 + i * 88
        d.rectangle((x, y0 - h * n / 100, x + 60, y0), fill=ORANGE if m == "Jun" else BLUE)
        d.text((x + 30, y0 - h * n / 100 - 14), str(n), font=F(20), fill="black", anchor="mm")
        d.text((x + 30, y0 + 20), m, font=F(20), fill="black", anchor="mm")
    d.line((x0, y0, 800, y0), fill="black", width=2)
    save(im, "chart")


def lines():
    im, d = new(832, 608)
    d.text((416, 30), "Water level of three lakes (cm)", font=F(28), fill="black", anchor="mm")
    x0, y0, h = 80, 520, 420
    for t in range(0, 251, 50):
        y = y0 - h * t / 250
        d.line((x0, y, 800, y), fill="#cccccc")
        d.text((x0 - 10, y), str(t), font=F(18), fill="black", anchor="rm")
    years = range(2017, 2025)
    X = [x0 + 30 + i * 95 for i in range(8)]
    for x, y in zip(X, years):
        d.text((x, y0 + 20), str(y), font=F(18), fill="black", anchor="mm")
    data = (("Lake Orta", RED, [200, 190, 180, 150, 140, 120, 100, 80]), ("Lake Vane", BLUE, [50, 60, 80, 100, 130, 160, 190, 220]),
            ("Lake Mirl", GREEN, [100, 110, 100, 50, 90, 100, 110, 100]))
    for i, (n, c, v) in enumerate(data):
        p = [(x, y0 - h * a / 250) for x, a in zip(X, v)]
        d.line(p, fill=c, width=4)
        for x, y in p:
            d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=c)
        d.rectangle((120 + i * 230, 570, 150 + i * 230, 584), fill=c)
        d.text((160 + i * 230, 577), n, font=F(20), fill="black", anchor="lm")
    save(im, "lines")


def table():
    im, d = new(1024, 704)
    d.text((40, 36), "Warehouse stock, section C", font=F(28), fill="black", anchor="lm")
    head = ("Code", "Item", "Colour", "Pieces", "Shelf", "Price")
    rows = [("KX-1042", "Copper pipe", "brown", 318, "C14", "7.45"), ("KX-1077", "Door hinge", "silver", 1260, "C02", "1.80"),
            ("KX-1093", "Paint brush", "green", 87, "C21", "3.15"), ("KX-1120", "Work lamp", "yellow", 45, "C09", "28.90"),
            ("KX-1138", "Rubber mat", "black", 132, "C17", "12.60"), ("KX-1154", "Wall hook", "white", 904, "C05", "0.95"),
            ("KX-1186", "Steel chain", "silver", 76, "C11", "16.20"), ("KX-1203", "Tool box", "red", 53, "C19", "34.50"),
            ("KX-1229", "Wood screw", "gold", 8450, "C01", "0.04"), ("KX-1251", "Garden hose", "green", 61, "C23", "22.75"),
            ("KX-1278", "Safety vest", "orange", 215, "C08", "6.30"), ("KX-1290", "Glass jar", "clear", 397, "C16", "2.10")]
    xs = (40, 190, 400, 560, 700, 840)
    for r, row in enumerate([head] + rows):
        y = 90 + r * 45
        if r % 2:
            d.rectangle((30, y - 22, 994, y + 22), fill="#eef2f8")
        for x, c in zip(xs, row):
            d.text((x, y), str(c), font=F(22), fill="black" if r else BLUE, anchor="lm")
    d.line((30, 113, 994, 113), fill="black", width=2)
    save(im, "table")


def invoice():
    im, d = new(928, 1216)
    t = lambda x, y, s, n=22, a="lm", c="black": d.text((x, y), s, font=F(n), fill=c, anchor=a)
    t(60, 70, "Brindle & Moss Ltd", 38, c=GREEN)
    t(60, 115, "14 Harbour Lane, Westby"); t(60, 145, "Phone 0555 018 274")
    t(868, 70, "INVOICE", 38, "rm")
    for i, (k, v) in enumerate((("Number", "BM-20931"), ("Date", "17 March 2025"), ("Due date", "16 April 2025"), ("Customer no.", "70418"))):
        t(560, 190 + i * 32, k); t(868, 190 + i * 32, v, a="rm")
    t(60, 190, "Bill to:"); t(60, 222, "Olwen Tarrant"); t(60, 254, "Pine Cottage, 3 Mill Road"); t(60, 286, "Eastfold")
    d.rectangle((50, 350, 878, 392), fill="#dfe9df")
    for x, s, a in ((60, "Description", "lm"), (560, "Qty", "rm"), (700, "Unit", "rm"), (868, "Amount", "rm")):
        t(x, 371, s, a=a)
    items = (("Oak table, 180 cm", 1, 640.0), ("Chair, linen seat", 6, 85.5), ("Shelf bracket", 14, 4.25), ("Beeswax polish", 3, 11.9), ("Delivery", 1, 48.0))
    tot = 0
    for i, (s, q, p) in enumerate(items):
        y = 425 + i * 48
        t(60, y, s); t(560, y, str(q), a="rm"); t(700, y, f"{p:.2f}", a="rm"); t(868, y, f"{q * p:.2f}", a="rm")
        d.line((50, y + 24, 878, y + 24), fill="#cccccc")
        tot += q * p
    vat = round(tot * 0.2, 2)
    for i, (k, v) in enumerate((("Subtotal", tot), ("VAT 20 %", vat), ("Total", tot + vat))):
        t(560, 710 + i * 42, k, 26 if i == 2 else 22); t(868, 710 + i * 42, f"{v:.2f}", 26 if i == 2 else 22, "rm")
    t(60, 900, "Payment by bank transfer. Account 4417 0092 6385, reference BM-20931.")
    t(60, 935, "Goods can be returned within 21 days.", 18)
    d.rectangle((600, 1020, 840, 1110), outline=RED, width=6)
    t(720, 1065, "PAID", 48, "mm", RED)
    save(im, "invoice")
    print(f"invoice: subtotal {tot:.2f} VAT {vat:.2f} total {tot + vat:.2f}")


def page():
    """an A4 page of small text with 24 numbered records (random words and codes): the OCR test, larger than the token limit"""
    r = random.Random(20251231)
    im, d = new(1240, 1754)
    d.text((620, 70), "Register of lost umbrellas", font=F(40), fill="black", anchor="mm")
    names = "Aldous Beryl Cosmo Delphine Edgar Fenella Gideon Hester Ivo Juno Kester Lavinia Magnus Nell Orson Petra Quentin Rosalind Silas Tabitha Ulric Verity Wilfred Xanthe".split()
    places = "the north ferry|the bakery in Elm Street|a green tram|the chess club|the old library|platform nine|the fish market|a mountain hut".split("|")
    out = []
    for i, n in enumerate(names):
        code = "".join(r.choice("ACEFHJKLMNPRTUVWXY") for _ in range(3)) + str(r.randint(1000, 9999))
        place, col, day = r.choice(places), r.choice("red blue black green yellow white".split()), r.randint(1, 28)
        y = 140 + i * 65
        d.text((80, y), f"{i + 1:02}.  {n} lost a {col} umbrella near {place} on day {day}. Code on the handle: {code}.", font=F(23), fill="black", anchor="lm")
        out.append((n, col, place, day, code))
    d.text((620, 1715), "Page 118", font=F(20), fill="black", anchor="mm")
    save(im, "page")
    for o in out:
        print("page:", *o, sep=" | ")


for f in (icon, shapes, chart, lines, table, invoice, page):
    f()
