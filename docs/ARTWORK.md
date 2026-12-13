# 首页插画与页面截图

首页使用 [landscape.webp](../web/static/landscape.webp)，通过内置 imagegen 生成原画，转成 WebP 供网页加载。未调用外部生图接口或 CLI。网页标题、按钮、波形、导航图标和三张示例封面由 HTML、CSS 和 SVG 绘制，文字可选取并适配不同屏宽。

![吉他与山峦](../web/static/landscape.webp)

## 生成提示词原文

```text
Use case: illustration-story
Asset type: wide panoramic decorative spot illustration for the right side of a Chinese guitar transcription web app, artwork only. Horizontal aspect ratio about 3:1.
Primary request: An elegant hand printed landscape with a single warm honey-amber dreadnought acoustic guitar in the foreground lying diagonally, large rounded wooden body near bottom middle, sound hole and delicate wood grain facing us, its fretted neck slanting slightly upwards towards the right and ending in a realistic three-a-side headstock, strings clearly follow the neck. Behind the guitar are layered distant mint and deep blue-green mountain ridges, a round muted golden sun, a few fine evergreen trees, two tiny birds and a few playful small hand-inked musical notes rising up and drifting to the left in the air. The guitar is the main subject.
Style: modern Japanese travel screen print meets vintage folk album art, sophisticated editorial ink drawing, refined hatching mixed with bold graphic color fields, subtle grain, generous white space. Selective palette of pine green, pale eucalyptus, sea glass teal, amber, warm yellow ochre and dark forest ink. Restrained, warm, light and fresh.
Composition: very wide low horizontal vignette, floating on a pure bright white background, all artwork in the central horizontal strip. The outer edges of the illustration, especially on the left and right, taper into white, with an irregular hand-drawn silhouette. A clean white margin at the very top. A long nearly flat baseline at the very bottom. Show the whole guitar and headstock. No text, no typography, no watermark, no page design, no border, no frame, no hands, no people, no extra instruments.
```

## 实际界面

[桌面首页](images/home.png) · [窄屏首页](images/mobile.png) · [练习页](images/score.png)

截图来自 `tests/browser_smoke.py` 启动的临时曲谱库。所有曲目都是程序内的示例，不含个人作品。
