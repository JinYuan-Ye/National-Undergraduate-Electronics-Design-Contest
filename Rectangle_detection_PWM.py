import time, os, sys
import math
import cv_lite
import ulab.numpy as np
from media.sensor import *
from media.display import *
from media.media import *
from machine import UART, FPIOA, PWM, Pin
from ybUtils.YbKey import YbKey  # 加入按键库

# --------------------------- 硬件初始化 ---------------------------
fpioa = FPIOA()
fpioa.set_function(43, fpioa.PWM1)
fpioa.set_function(42, fpioa.PWM0)
fpioa.set_function(3, FPIOA.UART1_TXD)
fpioa.set_function(4, FPIOA.UART1_RXD)

Pin_32 = Pin(32, Pin.OUT, pull=Pin.PULL_NONE, drive=7)
Pin_32.value(0)

uart = UART(UART.UART1, 115200)
pwm_hor = PWM(1, 50, 7.5, enable=True)
pwm_ver = PWM(0, 50, 7.5, enable=True)

lcd_width = 640
lcd_height = 480
sensor = Sensor()
sensor.reset()
sensor.set_framesize(width=320, height=240)
sensor.set_pixformat(Sensor.RGB565)
Display.init(Display.ST7701, width=lcd_width, height=lcd_height, to_ide=True)
MediaManager.init()
sensor.run()

# --------------------------- 等待物理按键按下后再进入识别 ---------------------------
key = YbKey()
print("等待按下物理按键（GPIO61）以进入矩形识别...")

while True:
    if key.is_pressed():
        print("检测到按键按下，立即进入识别矩形")
        while key.is_pressed():
            time.sleep_ms(50)
        break
    time.sleep_ms(100)

# --------------------------- 核心参数配置 ---------------------------
canny_thresh1 = 50
canny_thresh2 = 150
approx_epsilon = 0.04
area_min_ratio = 0.005
max_angle_cos = 0.3
gaussian_blur_size = 3
MIN_AREA = 500
MAX_AREA = 60000
MIN_ASPECT_RATIO = 0.5
MAX_ASPECT_RATIO = 1.8

IMG_W, IMG_H = 320, 240
CENTER_X = IMG_W // 2
CENTER_Y = IMG_H // 2

servo_hor_angle = 90
servo_ver_angle = 90
MIN_HOR_ANGLE = 30
MAX_HOR_ANGLE = 200
MIN_VER_ANGLE = 60
MAX_VER_ANGLE = 120

KP_HOR = 0.25
KD_HOR = 0.04
KP_VER = 0.3
KD_VER = 0.04
last_err_x = 0
last_err_y = 0

PIXEL_TO_DEG_X = 60.0 / IMG_W
PIXEL_TO_DEG_Y = 45.0 / IMG_H

SCANNING = 0
TRACKING = 1
system_state = SCANNING
scan_direction = 1
tracking_start_time = 0
TARGET_LOST_DELAY = 2.0

triggered = False
ALIGN_THRESHOLD = 10

PURPLE_THRESHOLD = (20, 60, 15, 70, -70, -20)
BASE_RADIUS = 45
POINTS_PER_CIRCLE = 24
RECT_WIDTH = 210
RECT_HEIGHT = 95

# --------------------------- 工具函数 ---------------------------
def calculate_distance(p1, p2):
    return math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])** 2)

def calculate_center(points):
    if not points:
        return (0, 0)
    sum_x = sum(p[0] for p in points)
    sum_y = sum(p[1] for p in points)
    return (sum_x / len(points), sum_y / len(points))

def is_valid_rect(corners):
    edges = [calculate_distance(corners[i], corners[(i+1)%4]) for i in range(4)]
    ratio1 = edges[0] / max(edges[2], 0.1)
    ratio2 = edges[1] / max(edges[3], 0.1)
    valid_ratio = 0.5 < ratio1 < 1.5 and 0.5 < ratio2 < 1.5

    area = 0
    for i in range(4):
        x1, y1 = corners[i]
        x2, y2 = corners[(i+1) % 4]
        area += (x1 * y2 - x2 * y1)
    area = abs(area) / 2
    valid_area = MIN_AREA < area < MAX_AREA

    width = max(p[0] for p in corners) - min(p[0] for p in corners)
    height = max(p[1] for p in corners) - min(p[1] for p in corners)
    aspect_ratio = width / max(height, 0.1)
    valid_aspect = MIN_ASPECT_RATIO < aspect_ratio < MAX_ASPECT_RATIO

    return valid_ratio and valid_area and valid_aspect

def angle_to_duty(angle):
    angle = max(0, min(180, angle))
    return 2.5 + (12.5 - 2.5) * angle / 180

def detect_purple_blobs(img):
    return img.find_blobs(
        [PURPLE_THRESHOLD],
        pixels_threshold=100,
        area_threshold=100,
        merge=True
    )

def send_circle_points(points):
    if not points:
        return
    count = len(points)
    msg = f"$$C,{count},"
    for x, y in points:
        msg += f"{x},{y},"
    msg = msg.rstrip(',') + "##"
    uart.write(msg)

def get_perspective_matrix(src_pts, dst_pts):
    A = []
    B = []
    for i in range(4):
        x, y = src_pts[i]
        u, v = dst_pts[i]
        A.append([x, y, 1, 0, 0, 0, -u*x, -u*y])
        A.append([0, 0, 0, x, y, 1, -v*x, -v*y])
        B.append(u)
        B.append(v)

    n = 8
    for i in range(n):
        max_row = i
        for j in range(i, len(A)):
            if abs(A[j][i]) > abs(A[max_row][i]):
                max_row = j
        A[i], A[max_row] = A[max_row], A[i]
        B[i], B[max_row] = B[max_row], B[i]

        pivot = A[i][i]
        if abs(pivot) < 1e-8:
            return None
        for j in range(i, n):
            A[i][j] /= pivot
        B[i] /= pivot

        for j in range(len(A)):
            if j != i and A[j][i] != 0:
                factor = A[j][i]
                for k in range(i, n):
                    A[j][k] -= factor * A[i][k]
                B[j] -= factor * B[i]

    return [
        [B[0], B[1], B[2]],
        [B[3], B[4], B[5]],
        [B[6], B[7], 1.0]
    ]

def transform_points(points, matrix):
    transformed = []
    for (x, y) in points:
        x_hom = x * matrix[0][0] + y * matrix[0][1] + matrix[0][2]
        y_hom = x * matrix[1][0] + y * matrix[1][1] + matrix[1][2]
        w_hom = x * matrix[2][0] + y * matrix[2][1] + matrix[2][2]
        if abs(w_hom) > 1e-8:
            transformed.append((x_hom / w_hom, y_hom / w_hom))
    return transformed

def sort_corners(corners):
    center = calculate_center(corners)
    sorted_corners = sorted(corners, key=lambda p: math.atan2(p[1]-center[1], p[0]-center[0]))
    if len(sorted_corners) == 4:
        left_top = min(sorted_corners, key=lambda p: p[0]+p[1])
        index = sorted_corners.index(left_top)
        sorted_corners = sorted_corners[index:] + sorted_corners[:index]
    return sorted_corners

def get_rectangle_orientation(corners):
    if len(corners) != 4:
        return 0
    top_edge = (corners[1][0] - corners[0][0], corners[1][1] - corners[0][1])
    right_edge = (corners[2][0] - corners[1][0], corners[2][1] - corners[1][1])
    if calculate_distance(corners[0], corners[1]) > calculate_distance(corners[1], corners[2]):
        main_edge = top_edge
    else:
        main_edge = right_edge
    return math.atan2(main_edge[1], main_edge[0])

# --------------------------- 主循环 ---------------------------
clock = time.clock()
image_shape = [sensor.height(), sensor.width()]
pwm_hor.duty(angle_to_duty(servo_hor_angle))
pwm_ver.duty(angle_to_duty(servo_ver_angle))

while True:
    clock.tick()
    img = sensor.snapshot()

    # 1. 紫色色块检测
    purple_blobs = detect_purple_blobs(img)
    for blob in purple_blobs:
        img.draw_rectangle(blob[0:4], color=(255, 0, 255), thickness=1)
        img.draw_cross(blob.cx(), blob.cy(), color=(255, 0, 255), thickness=1)

    # 2. 矩形检测与筛选
    gray_img = img.to_grayscale()
    img_np = gray_img.to_numpy_ref()
    rects = cv_lite.grayscale_find_rectangles_with_corners(
        image_shape, img_np, canny_thresh1, canny_thresh2,
        approx_epsilon, area_min_ratio, max_angle_cos, gaussian_blur_size
    )

    min_area = float('inf')
    smallest_rect_corners = None
    for rect in rects:
        corners = [
            (rect[4], rect[5]), (rect[6], rect[7]),
            (rect[8], rect[9]), (rect[10], rect[11])
        ]
        if is_valid_rect(corners):
            area = rect[2] * rect[3]
            if area < min_area:
                min_area = area
                smallest_rect_corners = corners

    # 3. 舵机控制逻辑
    if system_state == SCANNING:
        img.draw_string_advanced(5, 5, 20, "Scanning...", color=(0, 255, 255))
        servo_hor_angle += scan_direction * 1
        if servo_hor_angle >= MAX_HOR_ANGLE:
            scan_direction = -1
        elif servo_hor_angle <= MIN_HOR_ANGLE:
            scan_direction = 1
        pwm_hor.duty(angle_to_duty(servo_hor_angle))
        triggered = False
        Pin_32.value(0)
        if smallest_rect_corners:
            system_state = TRACKING
            tracking_start_time = time.time()
            img.draw_string_advanced(5, 30, 20, "Target found!", color=(0, 255, 0))

    elif system_state == TRACKING:
        if smallest_rect_corners:
            sorted_corners = sort_corners(smallest_rect_corners)
            rect_cx, rect_cy = calculate_center(sorted_corners)
            rect_cx = int(rect_cx)
            rect_cy = int(rect_cy)
            for i in range(4):
                x1, y1 = sorted_corners[i]
                x2, y2 = sorted_corners[(i+1) % 4]
                img.draw_line(x1, y1, x2, y2, color=(255, 0, 0), thickness=2)
            img.draw_circle(rect_cx, rect_cy, 6, color=(0, 0, 255), thickness=2)
            img.draw_line(CENTER_X-10, CENTER_Y, CENTER_X+10, CENTER_Y, color=(255, 255, 0), thickness=2)
            img.draw_line(CENTER_X, CENTER_Y-10, CENTER_X, CENTER_Y+10, color=(255, 255, 0), thickness=2)

            err_x = rect_cx - CENTER_X
            d_err_x = err_x - last_err_x
            last_err_x = err_x
            delta_hor = (KP_HOR * err_x + KD_HOR * d_err_x) * PIXEL_TO_DEG_X
            servo_hor_angle -= delta_hor
            servo_hor_angle = max(MIN_HOR_ANGLE, min(MAX_HOR_ANGLE, servo_hor_angle))
            pwm_hor.duty(angle_to_duty(servo_hor_angle))

            err_y = rect_cy - CENTER_Y
            d_err_y = err_y - last_err_y
            last_err_y = err_y
            delta_ver = (KP_VER * err_y + KD_VER * d_err_y) * PIXEL_TO_DEG_Y
            servo_ver_angle -= delta_ver
            servo_ver_angle = max(MIN_VER_ANGLE, min(MAX_VER_ANGLE, servo_ver_angle))
            pwm_ver.duty(angle_to_duty(servo_ver_angle))

            img.draw_string_advanced(5, 5, 20, "Tracking...", color=(0, 255, 0))
            img.draw_string_advanced(5, 30, 20, f"H:%.1f V:%.1f" % (servo_hor_angle, servo_ver_angle), color=(255, 255, 0))

            if not triggered and abs(err_x) < ALIGN_THRESHOLD and abs(err_y) < ALIGN_THRESHOLD:
                Pin_32.value(1)
                triggered = True
                img.draw_string_advanced(5, 55, 20, "Pin33: HIGH", color=(0, 255, 255))
            elif triggered:
                img.draw_string_advanced(5, 55, 20, "Pin33: HIGH", color=(0, 255, 255))

            virtual_rect = [(0, 0), (RECT_WIDTH, 0), (RECT_WIDTH, RECT_HEIGHT), (0, RECT_HEIGHT)]
            virtual_center = (RECT_WIDTH / 2, RECT_HEIGHT / 2)
            virtual_circle_points = []
            for i in range(POINTS_PER_CIRCLE):
                angle_rad = 2 * math.pi * i / POINTS_PER_CIRCLE
                x_virt = virtual_center[0] + BASE_RADIUS * math.cos(angle_rad)
                y_virt = virtual_center[1] + BASE_RADIUS * math.sin(angle_rad)
                virtual_circle_points.append((x_virt, y_virt))
            matrix = get_perspective_matrix(virtual_rect, sorted_corners)
            if matrix:
                mapped_points = transform_points(virtual_circle_points, matrix)
                int_points = [(int(round(x)), int(round(y))) for x, y in mapped_points]
                for (px, py) in int_points:
                    img.draw_circle(px, py, 2, color=(255, 0, 255), thickness=2)
                send_circle_points(int_points)

        else:
            img.draw_string_advanced(5, 30, 20, "Target lost", color=(255, 0, 0))
            if time.time() - tracking_start_time > TARGET_LOST_DELAY:
                system_state = SCANNING
                Pin_32.value(0)
                triggered = False

    fps = clock.fps()
    img.draw_string_advanced(10, 10, 20, f"FPS: {fps:.1f}", color=(255, 255, 255))
    Display.show_image(img,
                      x=round((lcd_width-sensor.width())/2),
                      y=round((lcd_height-sensor.height())/2))
    print(f"FPS: {fps:.1f}, State: {'SCANNING' if system_state == SCANNING else 'TRACKING'}")
