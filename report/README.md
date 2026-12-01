# Overleaf 编译说明

1. 上传本目录内容（独立 ZIP 根目录应直接出现 `main.tex`）。
2. Compiler 选择 **XeLaTeX**，Main document 选择 `main.tex`。
3. 在 `metadata.tex` 填写个人信息和日期；仓库 URL 已填写，未知个人信息保留空白。
4. 编译两次，下载 PDF。本版封面 1 页、正文 4 页。

`figures/` 是代码真实生成的图片；`results.tex` 是从 `outputs/metrics.json` 自动导出的数值。若重新运行 Python 项目，执行项目根目录的 `python prepare_report.py` 再编译。

中文使用 Noto Serif CJK SC / Noto Sans CJK SC，等宽字体 DejaVu Sans Mono，使用 XeLaTeX 的字体与中文断行支持。本地编译需安装上述字体和常规 TeX Live 宏包。

参考模板：https://github.com/ChaoFan996/Experiment-Report-Template-SZU
保留模板来源与封面结构；省去空白教师评分页，正文中用红色标示本次补全范围。
