# -*- coding: utf-8 -*-
"""CV HW1: color analysis, document restoration and video denoising.

Exported from CV_HW1_Report_Final.ipynb. Run from the folder that contains the inputs
(Peppers.png, scanned_document.png, park_video.mp4) or a data/ subfolder; results go to outputs/.
"""


# Setup and helper functions
from pathlib import Path
import math
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
try:
    from IPython.display import display
except ImportError:
    display = print

np.set_printoptions(precision=4, suppress=True)
plt.rcParams['figure.figsize'] = (11, 5)
plt.rcParams['figure.dpi'] = 110

ROOT = Path.cwd()
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
SEED = 1405


# Locate input files
def locate_input(filename):
    candidates = [ROOT / filename, ROOT / 'data' / filename]
    for f in candidates:
        if f.is_file():
            return f
    print(f'⚠️ فایل {filename} پیدا نشد. آن را کنار نوت‌بوک یا در پوشه data قرار دهید.')
    return None


def save_rgb(filename, rgb):
    cv2.imwrite(str(OUT / filename), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def save_gray(filename, gray):
    cv2.imwrite(str(OUT / filename), gray)


def show_images(images, titles, rows=1, figsize=None, cmaps=None):
    n = len(images)
    cols = int(np.ceil(n / rows))
    fig, axes = plt.subplots(rows, cols, figsize=figsize or (4.4*cols, 3.5*rows), squeeze=False)
    for j, (img, title) in enumerate(zip(images, titles)):
        ax = axes.flat[j]
        ax.imshow(img, cmap=(cmaps[j] if cmaps else ('gray' if img.ndim == 2 else None)),
                  vmin=(0 if img.ndim == 2 else None), vmax=(255 if img.ndim == 2 else None))
        ax.set_title(title, fontsize=10)
        ax.axis('off')
    for ax in axes.flat[n:]:
        ax.axis('off')
    fig.tight_layout()
    plt.show()


def gray_hist(gray, label=None):
    vals = np.asarray(gray, dtype=np.uint8).ravel()
    plt.hist(vals, bins=256, range=(0, 256), alpha=0.7, label=label)
    plt.xlim(0,255)
    plt.xlabel('Intensity (0..255)')
    plt.ylabel('Pixel count')
    if label:
        plt.legend()


def rms_contrast(img):
    # Compute normalized RMS contrast
    return float(np.asarray(img, dtype=np.float64).std() / 255.0)


def psnr(reference, estimate):
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(estimate, dtype=np.float64)
    mse = float(np.mean((a-b)**2))
    return math.inf if mse == 0 else 10.0*math.log10((255.0**2)/mse)


def mask_iou(reference, predicted):
    a, b = reference > 0, predicted > 0
    intersection = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    return 1.0 if union == 0 else intersection/union

print('OpenCV:', cv2.__version__, '| outputs folder:', OUT.relative_to(ROOT))


# Input files
from pathlib import Path

input_files = ['Peppers.png', 'scanned_document.png', 'park_video.mp4']
missing = [f for f in input_files if locate_input(f) is None]

if missing:
    try:
        from google.colab import files
        files.upload()
    except ImportError:
        pass

remaining = [f for f in input_files if locate_input(f) is None]
if remaining:
    raise FileNotFoundError('Missing input files: ' + ', '.join(remaining))
print('Input files:', ', '.join(input_files))


# Part 1, Q1: image properties
peppers_path = locate_input('Peppers.png')
peppers_bgr = cv2.imread(str(peppers_path), cv2.IMREAD_COLOR) if peppers_path else None
if peppers_bgr is None:
    print('بخش اول: منتظر فایل Peppers.png')
else:
    peppers_rgb = cv2.cvtColor(peppers_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = peppers_bgr.shape
    print(f'Width={w}, Height={h}; array shape={peppers_bgr.shape}')
    print(f'Data type={peppers_bgr.dtype}; channels={ch}; channel order=BGR')
    print(f'Actual pixel range: {peppers_bgr.min()} ... {peppers_bgr.max()}')
    print('Permitted range for uint8: 0 ... 255')
    for label, c in zip(('B','G','R'), cv2.split(peppers_bgr)):
        print(f'{label}: min={c.min()}, max={c.max()}')
    show_images([peppers_rgb], ['Original Peppers (RGB)'])


# Part 1, Q2: grayscale and binary conversion
if peppers_bgr is not None:
    peppers_gray = cv2.cvtColor(peppers_bgr, cv2.COLOR_BGR2GRAY)
    otsu_t, peppers_binary = cv2.threshold(peppers_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    print(f'Binary method: global Otsu, threshold = {otsu_t:.1f} (on 0..255)')
    show_images([peppers_rgb, peppers_gray, peppers_binary],
                ['RGB', 'Grayscale', f'Binary (Otsu t={otsu_t:.0f})'])
    save_gray('part1_gray.png', peppers_gray)
    save_gray('part1_binary.png', peppers_binary)


# Part 1, Q3: RGB and HSV channels
if peppers_bgr is not None:
    peppers_hsv = cv2.cvtColor(peppers_bgr, cv2.COLOR_BGR2HSV)
    r, g, b = cv2.split(peppers_rgb)
    hue, sat, val = cv2.split(peppers_hsv)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, chan, title, cmap, vmax in zip(axes.flat,
                   [r, g, b, hue, sat, val],
                   ['Red channel', 'Green channel', 'Blue channel', 'Hue (H)', 'Saturation (S)', 'Value (V)'],
                   ['gray', 'gray', 'gray', 'hsv', 'gray', 'gray'],
                   [255, 255, 255, 179, 255, 255]):
        im = ax.imshow(chan, cmap=cmap, vmin=0, vmax=vmax)
        ax.set_title(title)
        ax.axis('off')
        fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
    plt.tight_layout(); plt.show()


# Part 1, Q4: green region extraction
GREEN_LOWER = np.array([35, 40, 40], dtype=np.uint8)
GREEN_UPPER = np.array([90, 255, 255], dtype=np.uint8)

# Extract green regions
def green_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return cv2.inRange(hsv, GREEN_LOWER, GREEN_UPPER)

if peppers_bgr is not None:
    base_green_mask = green_mask(peppers_rgb)
    green_selected = cv2.bitwise_and(peppers_rgb, peppers_rgb, mask=base_green_mask)
    print('HSV lower:', GREEN_LOWER.tolist(), '| upper:', GREEN_UPPER.tolist())
    print('Detected green pixels:', int(np.count_nonzero(base_green_mask)),
          '| ratio:', f'{np.mean(base_green_mask>0):.2%}')
    show_images([peppers_rgb, base_green_mask, green_selected],
                ['Original RGB', 'Green binary mask', 'Masked green regions'])
    save_gray('part1_green_mask.png', base_green_mask)
    save_rgb('part1_green_extracted.png', green_selected)


# Part 1, Q5: histogram and RMS contrast
if peppers_bgr is not None:
    mean_gray = float(peppers_gray.mean())
    contrast_high = np.clip((peppers_gray.astype(np.float32) - mean_gray)*1.45 + mean_gray, 0, 255).astype(np.uint8)
    contrast_low  = np.clip((peppers_gray.astype(np.float32) - mean_gray)*0.65 + mean_gray, 0, 255).astype(np.uint8)
    contrast_df = pd.DataFrame({
        'Image': ['Original', 'High contrast (alpha=1.45)', 'Low contrast (alpha=0.65)'],
        'RMS (normalized)': [rms_contrast(x) for x in [peppers_gray, contrast_high, contrast_low]]
    })
    display(contrast_df.round(5))
    contrast_df.to_csv(OUT/'part1_rms_contrast.csv', index=False)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for i,(img,name) in enumerate(zip([peppers_gray, contrast_high, contrast_low], contrast_df.Image)):
        axes[0,i].imshow(img, cmap='gray', vmin=0, vmax=255)
        axes[0,i].set_title(name); axes[0,i].axis('off')
        axes[1,i].hist(img.ravel(), bins=256, range=(0,256))
        axes[1,i].set_xlim(0,255); axes[1,i].set_xlabel('Intensity'); axes[1,i].set_ylabel('Count')
    plt.tight_layout(); plt.savefig(OUT/'part1_contrast_histograms.png', bbox_inches='tight'); plt.show()
    save_gray('part1_high_contrast.png', contrast_high)
    save_gray('part1_low_contrast.png', contrast_low)


# Part 1, Q6: low-light enhancement
# Enhance the value channel
def enhance_value(rgb, mode):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    v = hsv[:,:,2]
    if mode == 'equalization':
        v2 = cv2.equalizeHist(v)
    elif mode == 'stretching':
        lo, hi = np.percentile(v, [1, 99])
        if hi <= lo:
            v2 = v.copy()
        else:
            v2 = np.rint(np.clip((v.astype(np.float32)-lo)*255/(hi-lo), 0, 255)).astype(np.uint8)
        print(f'Histogram stretching: V percentile p1={lo:.1f}, p99={hi:.1f}')
    else:
        raise ValueError(mode)
    hsv[:,:,2] = v2
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

if peppers_bgr is not None:
    dark_rgb = np.clip(peppers_rgb.astype(np.float32)*0.35, 0, 255).astype(np.uint8)
    eq_rgb = enhance_value(dark_rgb, 'equalization')
    stretch_rgb = enhance_value(dark_rgb, 'stretching')
    part1_variants = [peppers_rgb, dark_rgb, eq_rgb, stretch_rgb]
    part1_names = ['Original', 'Dark (0.35x)', 'V equalization', 'V stretching']
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for j, (rgb, name) in enumerate(zip(part1_variants, part1_names)):
        axes[0,j].imshow(rgb); axes[0,j].set_title(name); axes[0,j].axis('off')
        v = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:,:,2]
        axes[1,j].hist(v.ravel(), bins=256, range=(0,256)); axes[1,j].set_xlim(0,255)
        axes[1,j].set_xlabel('V (0..255)'); axes[1,j].set_ylabel('Count')
    plt.tight_layout(); plt.savefig(OUT/'part1_illumination_comparison.png', bbox_inches='tight'); plt.show()
    for name, img in zip(['original','dark','equalized','stretched'],part1_variants):
        save_rgb('part1_'+name+'.png', img)


# Part 1, Q7: effect of enhancement on green detection
if peppers_bgr is not None:
    masks = [green_mask(img) for img in part1_variants]
    mask_stats = pd.DataFrame([{
        'Image': name, 'Green pixels': int(np.count_nonzero(mask)),
        'Green ratio (%)': 100*float(np.mean(mask>0)),
        'IoU vs original mask': mask_iou(masks[0], mask)
    } for name, mask in zip(part1_names, masks)])
    display(mask_stats.round(4))
    mask_stats.to_csv(OUT/'part1_green_mask_comparison.csv', index=False)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for j,(rgb,mask,name) in enumerate(zip(part1_variants,masks,part1_names)):
        axes[0,j].imshow(mask, cmap='gray', vmin=0, vmax=255)
        axes[0,j].set_title(name+' mask'); axes[0,j].axis('off')
        axes[1,j].imshow(cv2.bitwise_and(rgb, rgb, mask=mask))
        axes[1,j].set_title(name+' selected'); axes[1,j].axis('off')
        save_gray(f'part1_mask_{j}.png', mask)
    plt.tight_layout(); plt.savefig(OUT/'part1_mask_comparison.png', bbox_inches='tight'); plt.show()


# Part 2, Q1: noise generation
scanned_path = locate_input('scanned_document.png')
doc_loaded = cv2.imread(str(scanned_path), cv2.IMREAD_UNCHANGED) if scanned_path else None
if doc_loaded is None:
    doc_original = None
    print('بخش دوم: منتظر فایل scanned_document.png')
else:
    print('Original shape:',doc_loaded.shape,'| dtype:',doc_loaded.dtype,
          '| actual pixel range:', int(doc_loaded.min()),int(doc_loaded.max()))
    if doc_loaded.ndim == 2:
        doc_original = doc_loaded.copy()
    elif doc_loaded.shape[2] == 4:
        doc_original = cv2.cvtColor(doc_loaded, cv2.COLOR_BGRA2GRAY)
    else:
        doc_original = cv2.cvtColor(doc_loaded, cv2.COLOR_BGR2GRAY)
    if doc_original.dtype != np.uint8:
        raise TypeError('The scanned image must be 8-bit; convert it to uint8 first.')


# Add salt and pepper noise
def add_salt_pepper(gray, density=0.05, rng=None):
    rng = np.random.default_rng(SEED) if rng is None else rng
    rand = rng.random(gray.shape[:2])
    noisy = gray.copy()
    noisy[rand < density/2] = 0
    noisy[(rand >= density/2) & (rand < density)] = 255
    return noisy


def add_gaussian(gray, std=18.0, rng=None):
    rng = np.random.default_rng(SEED) if rng is None else rng
    noise = rng.normal(0.0, std, size=gray.shape)
    return np.clip(gray.astype(np.float32)+noise, 0, 255).round().astype(np.uint8)

if doc_original is not None:
    rng = np.random.default_rng(SEED)
    doc_sp = add_salt_pepper(doc_original, 0.05, rng)
    doc_gauss = add_gaussian(doc_original, 18.0, rng)
    print('Salt-and-pepper: density=0.05, equal salt/pepper probabilities')
    print('Gaussian: mean=0, sigma=18 (uint8 intensity scale)')
    show_images([doc_original, doc_sp, doc_gauss],
                ['Original document','Salt & Pepper (5%)','Gaussian (sigma=18)'])
    save_gray('part2_document_original.png', doc_original)
    save_gray('part2_salt_pepper.png', doc_sp)
    save_gray('part2_gaussian_noise.png', doc_gauss)


# Part 2, Q2: manual convolution and median
def manual_convolution(image, kernel):
    """Apply 2D convolution with reflected borders."""
    image = np.asarray(image)
    kernel = np.asarray(kernel, dtype=np.float64)
    if image.ndim != 2 or kernel.ndim != 2 or not kernel.size:
        raise ValueError('Expected a 2-D grayscale image and 2-D nonempty kernel')
    h, w = image.shape
    kh, kw = kernel.shape
    top, left = kh//2, kw//2
    bottom, right = kh-1-top, kw-1-left
    # Reflect image borders
    padded = np.pad(image.astype(np.float64), ((top,bottom),(left,right)), mode='reflect')
    # Flip the kernel
    flipped = kernel[::-1, ::-1]
    result = np.zeros((h, w), dtype=np.float64)
    for y in range(kh):
        for x in range(kw):
            result += flipped[y,x] * padded[y:y+h, x:x+w]
    return result


def manual_median3(image):
    """Compute the median of each 3x3 neighborhood."""
    if image.ndim != 2:
        raise ValueError('Expected a 2D image')
    h, w = image.shape
    pad = np.pad(image, ((1,1),(1,1)), mode='reflect')
    neighbors = np.stack([pad[y:y+h, x:x+w] for y in range(3) for x in range(3)], axis=0)
    return np.median(neighbors, axis=0).astype(image.dtype)


def image_uint8(x):
    return np.rint(np.clip(x, 0, 255)).astype(np.uint8)


# Part 2, Q3: low-pass filters
MEAN_3 = np.ones((3,3), dtype=np.float64) / 9.0
ax = np.arange(-2,3, dtype=np.float64)
g1 = np.exp(-0.5*(ax/1.0)**2)
GAUSS_5 = np.outer(g1,g1)
GAUSS_5 /= GAUSS_5.sum()


def apply_manual_lowpass(noisy):
    return {
        'Mean 3x3': image_uint8(manual_convolution(noisy, MEAN_3)),
        'Gaussian 5x5': image_uint8(manual_convolution(noisy, GAUSS_5)),
        'Median 3x3': manual_median3(noisy),
    }

if doc_original is not None:
    # Apply spatial filters
    manual_outputs = {'Salt & Pepper': apply_manual_lowpass(doc_sp),
                      'Gaussian noise': apply_manual_lowpass(doc_gauss)}
    fig, axes = plt.subplots(2, 4, figsize=(16, 9))
    for row,(name,noisy) in enumerate([('Salt & Pepper',doc_sp),('Gaussian noise',doc_gauss)]):
        imgs = [noisy] + list(manual_outputs[name].values())
        titles = [name] + list(manual_outputs[name].keys())
        for col,(img,title) in enumerate(zip(imgs,titles)):
            axes[row,col].imshow(img,cmap='gray',vmin=0,vmax=255)
            axes[row,col].set_title(title);axes[row,col].axis('off')
        for filter_name, result in manual_outputs[name].items():
            slug = filter_name.lower().replace(' ','_')
            save_gray(f'part2_manual_{row}_{slug}.png',result)
    plt.tight_layout(); plt.savefig(OUT/'part2_lowpass_comparison.png',bbox_inches='tight'); plt.show()


# Part 2, Q4: high-pass filters and edges
SOBEL_X = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T
LAPLACE = np.array([[0,1,0],[1,-4,1],[0,1,0]], dtype=np.float64)


def manual_edges(img):
    gx = manual_convolution(img,SOBEL_X)
    gy = manual_convolution(img,SOBEL_Y)
    lap = manual_convolution(img,LAPLACE)
    # Compute edge magnitude
    return image_uint8(np.hypot(gx,gy)), image_uint8(np.abs(lap))

if doc_original is not None:
    edge_inputs = [('Original',doc_original), ('Salt & Pepper',doc_sp),
                   ('After median',manual_outputs['Salt & Pepper']['Median 3x3'])]
    fig, axes = plt.subplots(3, 3, figsize=(13, 12))
    for row,(name,img) in enumerate(edge_inputs):
        sobel,lap = manual_edges(img)
        for col,(display_img,title) in enumerate(zip([img,sobel,lap],[name,'Sobel magnitude','Laplacian abs'])):
            axes[row,col].imshow(display_img,cmap='gray',vmin=0,vmax=255)
            axes[row,col].set_title(title); axes[row,col].axis('off')
        save_gray(f'part2_sobel_{row}.png',sobel)
        save_gray(f'part2_laplacian_{row}.png',lap)
    plt.tight_layout(); plt.savefig(OUT/'part2_edges.png',bbox_inches='tight'); plt.show()


# Part 2, Q5: comparison with OpenCV and PSNR
TEXT_CROP = (0.505, 0.600, 0.070, 0.240)  # rows y1,y2 and columns x1,x2 as fractions


def apply_opencv_lowpass(noisy):
    return {
        'Mean 3x3': cv2.blur(noisy,(3,3),borderType=cv2.BORDER_REFLECT_101),
        'Gaussian 5x5': cv2.GaussianBlur(noisy,(5,5),sigmaX=1.0,sigmaY=1.0,borderType=cv2.BORDER_REFLECT_101),
        'Median 3x3': cv2.medianBlur(noisy,3),
    }


def opencv_edges(img):
    gx = cv2.Sobel(img,cv2.CV_64F,1,0,ksize=3,borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(img,cv2.CV_64F,0,1,ksize=3,borderType=cv2.BORDER_REFLECT_101)
    lap = cv2.Laplacian(img,cv2.CV_64F,ksize=1,borderType=cv2.BORDER_REFLECT_101)
    return image_uint8(np.hypot(gx,gy)), image_uint8(np.abs(lap))

if doc_original is not None:
    # Compare manual and OpenCV results
    comparison_rows = []
    for noise_name, noisy in [('Salt & Pepper',doc_sp),('Gaussian noise',doc_gauss)]:
        cv_results = apply_opencv_lowpass(noisy)
        for filt in ['Mean 3x3','Gaussian 5x5','Median 3x3']:
            man, cv_img = manual_outputs[noise_name][filt], cv_results[filt]
            diff = np.abs(man.astype(np.int16)-cv_img.astype(np.int16))
            comparison_rows.append({
                'Noise':noise_name, 'Filter':filt,
                'PSNR manual (dB)':psnr(doc_original,man),
                'PSNR OpenCV (dB)':psnr(doc_original,cv_img),
                'MAE manual vs CV':float(np.mean(diff)),
                'Max difference':int(np.max(diff))
            })
    comparison_df = pd.DataFrame(comparison_rows)
    display(comparison_df.round(4))
    comparison_df.to_csv(OUT/'part2_psnr_comparison.csv',index=False)
    print('\nBest manual PSNR per noise (not necessarily best legibility):')
    for noise_name in ['Salt & Pepper','Gaussian noise']:
        temp = comparison_df[comparison_df.Noise==noise_name]
        row = temp.loc[temp['PSNR manual (dB)'].idxmax()]
        print(f'{noise_name}: {row["Filter"]} (PSNR={row["PSNR manual (dB)"]:.2f} dB)')

    edge_diff_rows=[]
    for label, img in edge_inputs:
        man_sobel, man_lap = manual_edges(img)
        cv_sobel, cv_lap = opencv_edges(img)
        for filt, a, b in [('Sobel',man_sobel,cv_sobel),('Laplacian',man_lap,cv_lap)]:
            diff=np.abs(a.astype(np.int16)-b.astype(np.int16))
            edge_diff_rows.append({'Input':label,'Filter':filt,
                                   'Mean absolute difference':float(diff.mean()),
                                   'Max difference':int(diff.max())})
    edge_df = pd.DataFrame(edge_diff_rows)
    display(edge_df.round(4))
    edge_df.to_csv(OUT/'part2_edge_manual_vs_opencv.csv', index=False)
    fig,axes=plt.subplots(3,4,figsize=(15,10))
    for row,(label,img) in enumerate(edge_inputs):
        m_s,m_l=manual_edges(img); c_s,c_l=opencv_edges(img)
        for col,(view,title) in enumerate(zip([m_s,c_s,m_l,c_l],
                [label+' manual Sobel','OpenCV Sobel','Manual Laplacian','OpenCV Laplacian'])):
            axes[row,col].imshow(view,cmap='gray',vmin=0,vmax=255)
            axes[row,col].set_title(title,fontsize=9);axes[row,col].axis('off')
    plt.tight_layout();plt.savefig(OUT/'part2_edges_manual_vs_opencv.png',bbox_inches='tight');plt.show()

# Locate manual vs OpenCV median differences (interior vs one-pixel border)
if doc_original is not None:
    border_rows = []
    for noise_name, noisy in [('Salt & Pepper', doc_sp), ('Gaussian noise', doc_gauss)]:
        manual = manual_median3(noisy)
        opencv = cv2.medianBlur(noisy, 3)
        diff = np.abs(manual.astype(np.int16) - opencv.astype(np.int16))
        interior = diff[1:-1, 1:-1]
        border = np.ones(diff.shape, dtype=bool)
        border[1:-1, 1:-1] = False
        border_rows.append({
            'Noise': noise_name,
            'Different pixels': int(np.count_nonzero(diff)),
            'Interior differences': int(np.count_nonzero(interior)),
            'Border differences': int(np.count_nonzero(diff[border])),
            'Border pixels': int(np.count_nonzero(border)),
            'Interior max difference': int(interior.max()),
            'Border max difference': int(diff[border].max())
        })
    border_df = pd.DataFrame(border_rows)
    display(border_df)
    border_df.to_csv(OUT / 'part2_median_border_analysis.csv', index=False)

# Zoom into a text region to compare letter edges
if doc_original is not None:
    h, w = doc_original.shape
    y1, y2 = int(TEXT_CROP[0]*h), int(TEXT_CROP[1]*h)
    x1, x2 = int(TEXT_CROP[2]*w), int(TEXT_CROP[3]*w)
    print(f'Text crop: rows {y1}:{y2}, columns {x1}:{x2}')
    fig, axes = plt.subplots(2, 5, figsize=(18, 5.0))
    for row, (noise_name, noisy) in enumerate([('Salt & Pepper', doc_sp), ('Gaussian noise', doc_gauss)]):
        images = [doc_original, noisy,
                  manual_outputs[noise_name]['Mean 3x3'],
                  manual_outputs[noise_name]['Gaussian 5x5'],
                  manual_outputs[noise_name]['Median 3x3']]
        titles = ['Original', noise_name, 'Mean 3x3', 'Gaussian 5x5', 'Median 3x3']
        for col, (img, title) in enumerate(zip(images, titles)):
            axes[row, col].imshow(img[y1:y2, x1:x2], cmap='gray', vmin=0, vmax=255, interpolation='nearest')
            axes[row, col].set_title(title)
            axes[row, col].axis('off')
    plt.tight_layout()
    plt.savefig(OUT / 'part2_text_detail_comparison.png', bbox_inches='tight', dpi=150)
    plt.show()

# Edge strength on the strongest 2% of original edges and leftover noise in flat areas
if doc_original is not None:
    def sobel_strength(img):
        return np.hypot(manual_convolution(img, SOBEL_X), manual_convolution(img, SOBEL_Y))
    ref_grad = sobel_strength(doc_original)
    strong_edges = ref_grad >= np.percentile(ref_grad, 98)
    flat_area = ref_grad < 1e-9
    edge_keep_rows = []
    for noise_name, noisy in [('Salt & Pepper', doc_sp), ('Gaussian noise', doc_gauss)]:
        for filt, img in [('No filter', noisy)] + list(manual_outputs[noise_name].items()):
            residual = img.astype(np.float64) - doc_original
            edge_keep_rows.append({'Noise': noise_name, 'Filter': filt,
                                   'Edge strength ratio': float(sobel_strength(img)[strong_edges].mean()
                                                                / ref_grad[strong_edges].mean()),
                                   'Flat-area RMSE': float(np.sqrt(np.mean(residual[flat_area]**2)))})
    print(f'Strong-edge pixels: {np.mean(strong_edges):.2%} | flat pixels: {np.mean(flat_area):.2%}')
    edge_keep_df = pd.DataFrame(edge_keep_rows)
    display(edge_keep_df.round(3))
    edge_keep_df.to_csv(OUT / 'part2_edge_strength_ratio.csv', index=False)


# Part 3, Q1: video properties
video_path = locate_input('park_video.mp4')
video_ok = False
if video_path is None:
    print('بخش سوم: منتظر فایل park_video.mp4')
else:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print('Cannot decode park_video.mp4; please check codec/file integrity.')
    else:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if frame_count <= 0:
            frame_count = 0
            while True:
                ok,_ = cap.read()
                if not ok: break
                frame_count += 1
        video_ok = video_fps > 0 and frame_count > 0 and frame_width > 0 and frame_height > 0
        if video_ok:
            video_info = pd.DataFrame([{'Frame count':frame_count,'FPS':video_fps,
                          'Frame width':frame_width,'Frame height':frame_height,
                          'Duration (sec)':frame_count/video_fps}])
            display(video_info)
            video_info.to_csv(OUT/'part3_video_metadata.csv',index=False)
        else:
            print('Invalid video metadata or no decoded frames.')
    cap.release()


# Part 3, Q2 to Q4: noisy and filtered videos
def make_video_writer(path, fps, width, height):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f'Cannot create {path}')
    return writer

if not video_ok:
    raise RuntimeError('Invalid input video')
cap = cv2.VideoCapture(str(video_path))
if not cap.isOpened():
    raise RuntimeError('Cannot open input video')

rng = np.random.default_rng(SEED)
SAMPLE_FRACTIONS = (0.10, 0.50, 0.90)
sample_idxs = sorted(set(int(f*(frame_count-1)) for f in SAMPLE_FRACTIONS))
samples = {}
video_outputs = ['noisy_video.mp4', 'filtered_video_1.mp4', 'filtered_video_2.mp4']
writers = []
pepper_pixels = salt_pixels = 0
i = 0
try:
    for name in video_outputs:
        writers.append(make_video_writer(OUT / name, video_fps, frame_width, frame_height))
    # Process video frames
    while True:
        ok, original_frame = cap.read()
        if not ok:
            break
        if original_frame.shape[:2] != (frame_height, frame_width):
            raise ValueError(f'Frame {i} has size {original_frame.shape[:2]}')
        # Count salt and pepper sites with the same random draw
        probe_rng = np.random.default_rng()
        probe_rng.bit_generator.state = rng.bit_generator.state
        probe = add_salt_pepper(np.full((frame_height, frame_width), 128, np.uint8), density=0.05, rng=probe_rng)
        pepper_pixels += int(np.count_nonzero(probe == 0))
        salt_pixels += int(np.count_nonzero(probe == 255))
        # Use a shared color channel mask
        noisy_frame = add_salt_pepper(original_frame, density=0.05, rng=rng)
        # Apply both filters independently
        median_frame = cv2.medianBlur(noisy_frame, 3)
        gauss_frame = cv2.GaussianBlur(noisy_frame, (5, 5), 1.2)
        for writer, frame in zip(writers, [noisy_frame, median_frame, gauss_frame]):
            writer.write(frame)
        if i in sample_idxs:
            samples[i] = tuple(x.copy() for x in [original_frame, noisy_frame, median_frame, gauss_frame])
        i += 1
        if i % 150 == 0:
            print(f'Processed {i}/{frame_count} frames')
finally:
    cap.release()
    for writer in writers:
        writer.release()

if i == 0:
    raise RuntimeError('No frame was decoded')
total_pixels = i * frame_width * frame_height
print('Frames decoded and written:', i, '| metadata frame count:', frame_count)
print(f'Pepper sites: {100*pepper_pixels/total_pixels:.3f}% | salt sites: {100*salt_pixels/total_pixels:.3f}% '
      f'| total: {100*(pepper_pixels+salt_pixels)/total_pixels:.3f}%')
print('Median filter: cv2.medianBlur, 3x3 window')
print('Gaussian filter: cv2.GaussianBlur, 5x5 kernel, sigma=1.2')
print('Video output files:', *(str((OUT / x).relative_to(ROOT)) for x in video_outputs), sep='\n  ')
if i != frame_count:
    print('Warning: decoded frame count differs from metadata')
first = samples[sample_idxs[0]]
show_images([cv2.cvtColor(x, cv2.COLOR_BGR2RGB) for x in first[:2]],
            [f'Original frame {sample_idxs[0]}', 'Same frame + 5% Salt & Pepper'], figsize=(15, 4.6))
crop = (slice(int(0.35*frame_height), int(0.65*frame_height)), slice(int(0.35*frame_width), int(0.65*frame_width)))
show_images([cv2.cvtColor(x[crop], cv2.COLOR_BGR2RGB) for x in first[:2]],
            ['Original (zoomed center)', 'Noisy (zoomed center)'], figsize=(15, 4.6))


# Part 3, Q5: frame comparison and output validation
def gray_gradient(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    return np.hypot(cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3))


def edge_ratio(reference, restored):
    # Edge strength kept on the strongest 2% of reference edges
    ref = gray_gradient(reference)
    strong = ref >= np.percentile(ref, 98)
    return float(gray_gradient(restored)[strong].mean() / ref[strong].mean())

if video_ok:
    sorted_samples = sorted(samples)
    if sorted_samples:
        fig,axes=plt.subplots(len(sorted_samples),4,
                    figsize=(16,2.9*len(sorted_samples)),squeeze=False)
        sample_rows = []
        for row,idx in enumerate(sorted_samples):
            orig,noisy,median,gaussian = samples[idx]
            pct = SAMPLE_FRACTIONS[row]
            for col,(img,name) in enumerate(zip([orig,noisy,median,gaussian],
                                 ['Original','Noisy 5%','Median 3x3','Gaussian 5x5'])):
                axes[row,col].imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
                axes[row,col].set_title(f'{name}\n{pct:.0%} video: frame {idx}, t={idx/video_fps:.2f}s',fontsize=10)
                axes[row,col].axis('off')
            sample_rows.append({'Position':f'{pct:.0%}','Frame':idx,'Time (s)':idx/video_fps,
                  'Noisy PSNR (dB)':psnr(orig,noisy),
                  'Median PSNR (dB)':psnr(orig,median),
                  'Gaussian PSNR (dB)':psnr(orig,gaussian),
                  'Median edge ratio':edge_ratio(orig,median),
                  'Gaussian edge ratio':edge_ratio(orig,gaussian)})
        plt.tight_layout();plt.savefig(OUT/'part3_three_frame_comparison.png',bbox_inches='tight');plt.show()
        sample_df = pd.DataFrame(sample_rows)
        display(sample_df.round(3))
        sample_df.to_csv(OUT/'part3_sample_psnr.csv',index=False)
        print('Mean over the three frames (before MP4 compression):')
        display(sample_df[['Noisy PSNR (dB)','Median PSNR (dB)','Gaussian PSNR (dB)',
                           'Median edge ratio','Gaussian edge ratio']].mean().round(3).to_frame('Mean').T)

        # Zoom into the path, trees and fence to compare details
        ys = slice(int(0.45*frame_height), int(0.80*frame_height))
        xs = slice(int(0.50*frame_width), int(0.80*frame_width))
        fig,axes=plt.subplots(len(sorted_samples),4,figsize=(16,3.6*len(sorted_samples)),squeeze=False)
        for row,idx in enumerate(sorted_samples):
            for col,(img,name) in enumerate(zip(samples[idx],['Original','Noisy 5%','Median 3x3','Gaussian 5x5'])):
                axes[row,col].imshow(cv2.cvtColor(img[ys,xs],cv2.COLOR_BGR2RGB),interpolation='nearest')
                axes[row,col].set_title(f'{name} (zoom), {SAMPLE_FRACTIONS[row]:.0%} video',fontsize=10)
                axes[row,col].axis('off')
        plt.tight_layout();plt.savefig(OUT/'part3_detail_comparison.png',bbox_inches='tight');plt.show()

    # Validate output videos
    validation_rows=[]
    decoded_psnr = {}
    for file in video_outputs:
        tested = cv2.VideoCapture(str(OUT/file))
        if not tested.isOpened():
            raise RuntimeError(f'Output cannot be opened: {file}')
        actual_frames = int(tested.get(cv2.CAP_PROP_FRAME_COUNT))
        decoded_frames = 0
        while True:
            ok, frame = tested.read()
            if not ok:
                break
            if decoded_frames in samples:
                decoded_psnr[(file, decoded_frames)] = psnr(samples[decoded_frames][0], frame)
            decoded_frames += 1
        actual_fps = float(tested.get(cv2.CAP_PROP_FPS))
        aw = int(tested.get(cv2.CAP_PROP_FRAME_WIDTH))
        ah = int(tested.get(cv2.CAP_PROP_FRAME_HEIGHT))
        tested.release()
        validation_rows.append({'File':file,'Frames':actual_frames,'FPS':actual_fps,
                                'Width':aw,'Height':ah,
                                'Same width/height':aw==frame_width and ah==frame_height,
                                'Same FPS':abs(actual_fps-video_fps)<0.05,
                                'Same decoded count':actual_frames==i,
                                'Decoded frames':decoded_frames,
                                'Valid frame count':decoded_frames==i})
    validation_df=pd.DataFrame(validation_rows)
    display(validation_df)
    validation_df.to_csv(OUT/'part3_video_validation.csv',index=False)
    assert validation_df['Same width/height'].all(), 'Frame dimensions not preserved'
    assert validation_df['Same FPS'].all(), 'FPS not preserved'
    if not validation_df['Same decoded count'].all():
        print('Warning: container-reported output frame counts differ; check manually.')
    assert validation_df['Valid frame count'].all(), 'Output frame count mismatch'

    mp4_df = pd.DataFrame([{'Frame':idx,
                            'Noisy MP4 PSNR (dB)':decoded_psnr[('noisy_video.mp4',idx)],
                            'Median MP4 PSNR (dB)':decoded_psnr[('filtered_video_1.mp4',idx)],
                            'Gaussian MP4 PSNR (dB)':decoded_psnr[('filtered_video_2.mp4',idx)]}
                           for idx in sorted(samples)])
    print('PSNR of the same frames read back from the MP4 files (after compression):')
    display(mp4_df.round(3))
    mp4_df.to_csv(OUT/'part3_sample_psnr_after_mp4.csv',index=False)
