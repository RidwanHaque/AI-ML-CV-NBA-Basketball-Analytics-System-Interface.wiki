<html>
<body>
<!--StartFragment--><html><head></head><body><div class="relative"><div class="prose text-pretty dark:prose-invert inline leading-normal break-words min-w-0 [word-break:break-word]"><p class="my-0">Certainly! Here’s a <strong>GitHub Wiki-compatible summary</strong> of your YOLOv5 custom training workflow, formatted in Markdown for easy copy-paste to your wiki or README.</p>
<h1 class="font-display first:mt-xs mb-3 mt-8 text-lg font-[500] leading-[1.5em] lg:text-xl dark:font-[475]" id="custom-yolov5-model-training-workflow">Custom YOLOv5 Model Training Workflow</h1>
<p class="my-0">This page documents the step-by-step process for fine-tuning a YOLOv5 object detection model using a custom basketball player dataset from Roboflow, running in a cloud notebook environment (Lightning AI Studio or similar).</p>
<h2 class="mb-2 mt-6 text-base font-[500] first:mt-0 md:text-lg dark:font-[475] [hr+&amp;]:mt-4" id=""><strong>Overview</strong></h2>
<p class="my-0">We fine-tune a pre-trained YOLOv5 model on a basketball player detection dataset. The process includes dataset preparation, model training, validation, and evaluation. All code and data management is performed in a Jupyter notebook environment.</p>
<h2 class="mb-2 mt-6 text-base font-[500] first:mt-0 md:text-lg dark:font-[475] [hr+&amp;]:mt-4" id=""><strong>1. Dataset Preparation</strong></h2>
<ul class="marker:text-textOff list-disc">
<li>
<p class="my-0"><strong>Source:</strong> Dataset is hosted and managed on <a rel="nofollow noopener" class="break-word hover:text-super hover:decoration-super underline decoration-from-font underline-offset-1 transition-all duration-300" target="_blank" href="https://roboflow.com/">Roboflow</a>.</p>
</li>
<li>
<p class="my-0"><strong>Download:</strong> Use the Roboflow API to download the dataset in YOLOv5 format.</p>
</li>
</ul>
&lt;details&gt;
&lt;summary&gt;Sample Download Code (Jupyter Notebook)&lt;/summary&gt;
<div class="w-full md:max-w-[90vw]"><pre class="not-prose w-full rounded font-mono text-sm font-extralight"><div class="codeWrapper text-textMainDark selection:text-super selection:bg-super/10 bg-offset dark:bg-offsetDark my-md relative flex flex-col rounded font-mono text-sm font-thin"><div class="translate-y-xs -translate-x-xs bottom-xl mb-xl sticky top-0 flex h-0 items-start justify-end"><button data-testid="copy-code-button" type="button" class="focus-visible:bg-offsetPlus dark:focus-visible:bg-offsetPlusDark hover:bg-offsetPlus text-textOff dark:text-textOffDark hover:text-textMain dark:hover:bg-offsetPlusDark dark:hover:text-textMainDark font-sans focus:outline-none outline-none outline-transparent transition duration-300 ease-out font-sans  select-none items-center relative group/button  justify-center text-center items-center rounded-full cursor-pointer active:scale-[0.97] active:duration-150 active:ease-outExpo origin-center whitespace-nowrap inline-flex text-sm h-8 aspect-square"><div class="flex items-center min-w-0 font-medium gap-1.5 justify-center"><div class="flex shrink-0 items-center justify-center size-4"><svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7999999999999998" stroke-linecap="round" stroke-linejoin="round" class="tabler-icon tabler-icon-copy "><path d="M7 7m0 2.667a2.667 2.667 0 0 1 2.667 -2.667h8.666a2.667 2.667 0 0 1 2.667 2.667v8.666a2.667 2.667 0 0 1 -2.667 2.667h-8.666a2.667 2.667 0 0 1 -2.667 -2.667z"></path><path d="M4.012 16.737a2.005 2.005 0 0 1 -1.012 -1.737v-10c0 -1.1 .9 -2 2 -2h10c.75 0 1.158 .385 1.5 1"></path></svg></div></div></button></div><div class="-mt-xl"><div><div data-testid="code-language-indicator" class="text-text-200 bg-background-300 py-xs px-sm inline-block rounded-br rounded-tl-[3px] font-thin">python</div></div><div class="pr-lg"><span style="font-size: inherit; font-family: inherit; background: transparent; color: rgb(197, 200, 198); border-radius: 3px; display: flex; line-height: 1.42857; overflow-x: auto; white-space: pre;"><code style="white-space: pre-wrap; font-size: inherit; font-family: inherit; line-height: 1.66667; padding: 8px;"><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"><span>!pip install roboflow
</span></span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;">
</span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"><span></span><span class="token token" style="color: rgb(178, 148, 187); font-weight: bolder;">from</span><span> roboflow </span><span class="token token" style="color: rgb(178, 148, 187); font-weight: bolder;">import</span><span> Roboflow
</span></span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"><span>rf </span><span class="token token operator">=</span><span> Roboflow</span><span class="token token punctuation">(</span><span>api_key</span><span class="token token operator">=</span><span class="token token" style="color: rgb(181, 189, 104);">"YOUR_API_KEY"</span><span class="token token punctuation">)</span><span>
</span></span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"><span>project </span><span class="token token operator">=</span><span> rf</span><span class="token token punctuation">.</span><span>workspace</span><span class="token token punctuation">(</span><span class="token token" style="color: rgb(181, 189, 104);">"workspace-5ujvu"</span><span class="token token punctuation">)</span><span class="token token punctuation">.</span><span>project</span><span class="token token punctuation">(</span><span class="token token" style="color: rgb(181, 189, 104);">"basketball-players-fy4c2-vfsuv"</span><span class="token token punctuation">)</span><span>
</span></span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"><span>version </span><span class="token token operator">=</span><span> project</span><span class="token token punctuation">.</span><span>version</span><span class="token token punctuation">(</span><span class="token token" style="color: rgb(222, 147, 95);">17</span><span class="token token punctuation">)</span><span>
</span></span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"><span>dataset </span><span class="token token operator">=</span><span> version</span><span class="token token punctuation">.</span><span>download</span><span class="token token punctuation">(</span><span class="token token" style="color: rgb(181, 189, 104);">"yolov5"</span><span class="token token punctuation">)</span><span>
</span></span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"></span></code></span></div></div></div></pre></div>
&lt;/details&gt;
<ul class="marker:text-textOff list-disc">
<li>
<p class="my-0"><strong>Dataset Structure:</strong><br>
After download, the dataset contains three main folders:</p>
<div class="w-full md:max-w-[90vw]"><pre class="not-prose w-full rounded font-mono text-sm font-extralight"><div class="codeWrapper text-textMainDark selection:text-super selection:bg-super/10 bg-offset dark:bg-offsetDark my-md relative flex flex-col rounded font-mono text-sm font-thin"><div class="translate-y-xs -translate-x-xs bottom-xl mb-xl sticky top-0 flex h-0 items-start justify-end"><button data-testid="copy-code-button" type="button" class="focus-visible:bg-offsetPlus dark:focus-visible:bg-offsetPlusDark hover:bg-offsetPlus text-textOff dark:text-textOffDark hover:text-textMain dark:hover:bg-offsetPlusDark dark:hover:text-textMainDark font-sans focus:outline-none outline-none outline-transparent transition duration-300 ease-out font-sans  select-none items-center relative group/button  justify-center text-center items-center rounded-full cursor-pointer active:scale-[0.97] active:duration-150 active:ease-outExpo origin-center whitespace-nowrap inline-flex text-sm h-8 aspect-square"><div class="flex items-center min-w-0 font-medium gap-1.5 justify-center"><div class="flex shrink-0 items-center justify-center size-4"><svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7999999999999998" stroke-linecap="round" stroke-linejoin="round" class="tabler-icon tabler-icon-copy "><path d="M7 7m0 2.667a2.667 2.667 0 0 1 2.667 -2.667h8.666a2.667 2.667 0 0 1 2.667 2.667v8.666a2.667 2.667 0 0 1 -2.667 2.667h-8.666a2.667 2.667 0 0 1 -2.667 -2.667z"></path><path d="M4.012 16.737a2.005 2.005 0 0 1 -1.012 -1.737v-10c0 -1.1 .9 -2 2 -2h10c.75 0 1.158 .385 1.5 1"></path></svg></div></div></button></div><div class="-mt-xl"><div><div data-testid="code-language-indicator" class="text-text-200 bg-background-300 py-xs px-sm inline-block rounded-br rounded-tl-[3px] font-thin">text</div></div><div class="pr-lg"><span style="font-size: inherit; font-family: inherit; background: transparent; color: rgb(197, 200, 198); border-radius: 3px; display: flex; line-height: 1.42857; overflow-x: auto; white-space: pre;"><code style="white-space: pre-wrap; font-size: inherit; font-family: inherit; line-height: 1.66667; padding: 8px;"><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"><span>Basketball-Players-17/
</span></span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;">  ├── train/
</span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;">  ├── valid/
</span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;">  └── test/
</span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"></span></code></span></div></div></div></pre></div>
<p class="my-0">Each subfolder contains:</p>
<ul class="marker:text-textOff list-disc">
<li>
<p class="my-0"><code>images/</code> — JPEG/PNG images.</p>
</li>
<li>
<p class="my-0"><code>labels/</code> — Text files with YOLO-format bounding box annotations.</p>
</li>
</ul>
</li>
<li>
<p class="my-0"><strong>YOLO Label Format:</strong><br>
Each <code>.txt</code> label file contains lines like:</p>
<div class="w-full md:max-w-[90vw]"><pre class="not-prose w-full rounded font-mono text-sm font-extralight"><div class="codeWrapper text-textMainDark selection:text-super selection:bg-super/10 bg-offset dark:bg-offsetDark my-md relative flex flex-col rounded font-mono text-sm font-thin"><div class="translate-y-xs -translate-x-xs bottom-xl mb-xl sticky top-0 flex h-0 items-start justify-end"><button data-testid="copy-code-button" type="button" class="focus-visible:bg-offsetPlus dark:focus-visible:bg-offsetPlusDark hover:bg-offsetPlus text-textOff dark:text-textOffDark hover:text-textMain dark:hover:bg-offsetPlusDark dark:hover:text-textMainDark font-sans focus:outline-none outline-none outline-transparent transition duration-300 ease-out font-sans  select-none items-center relative group/button  justify-center text-center items-center rounded-full cursor-pointer active:scale-[0.97] active:duration-150 active:ease-outExpo origin-center whitespace-nowrap inline-flex text-sm h-8 aspect-square"><div class="flex items-center min-w-0 font-medium gap-1.5 justify-center"><div class="flex shrink-0 items-center justify-center size-4"><svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7999999999999998" stroke-linecap="round" stroke-linejoin="round" class="tabler-icon tabler-icon-copy "><path d="M7 7m0 2.667a2.667 2.667 0 0 1 2.667 -2.667h8.666a2.667 2.667 0 0 1 2.667 2.667v8.666a2.667 2.667 0 0 1 -2.667 2.667h-8.666a2.667 2.667 0 0 1 -2.667 -2.667z"></path><path d="M4.012 16.737a2.005 2.005 0 0 1 -1.012 -1.737v-10c0 -1.1 .9 -2 2 -2h10c.75 0 1.158 .385 1.5 1"></path></svg></div></div></button></div><div class="-mt-xl"><div><div data-testid="code-language-indicator" class="text-text-200 bg-background-300 py-xs px-sm inline-block rounded-br rounded-tl-[3px] font-thin">text</div></div><div class="pr-lg"><span style="font-size: inherit; font-family: inherit; background: transparent; color: rgb(197, 200, 198); border-radius: 3px; display: flex; line-height: 1.42857; overflow-x: auto; white-space: pre;"><code style="white-space: pre-wrap; font-size: inherit; font-family: inherit; line-height: 1.66667; padding: 8px;"><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"><span>class_id center_x center_y width height
</span></span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"></span></code></span></div></div></div></pre></div>
<p class="my-0">All coordinates are normalized (values between 0 and 1). Multiple lines = multiple objects per image.</p>
</li>
</ul>
<h2 class="mb-2 mt-6 text-base font-[500] first:mt-0 md:text-lg dark:font-[475] [hr+&amp;]:mt-4" id=""><strong>2. Model Training</strong></h2>
<ul class="marker:text-textOff list-disc">
<li>
<p class="my-0"><strong>Install YOLOv5 (Ultralytics) Library:</strong></p>
<div class="w-full md:max-w-[90vw]"><pre class="not-prose w-full rounded font-mono text-sm font-extralight"><div class="codeWrapper text-textMainDark selection:text-super selection:bg-super/10 bg-offset dark:bg-offsetDark my-md relative flex flex-col rounded font-mono text-sm font-thin"><div class="translate-y-xs -translate-x-xs bottom-xl mb-xl sticky top-0 flex h-0 items-start justify-end"><button data-testid="copy-code-button" type="button" class="focus-visible:bg-offsetPlus dark:focus-visible:bg-offsetPlusDark hover:bg-offsetPlus text-textOff dark:text-textOffDark hover:text-textMain dark:hover:bg-offsetPlusDark dark:hover:text-textMainDark font-sans focus:outline-none outline-none outline-transparent transition duration-300 ease-out font-sans  select-none items-center relative group/button  justify-center text-center items-center rounded-full cursor-pointer active:scale-[0.97] active:duration-150 active:ease-outExpo origin-center whitespace-nowrap inline-flex text-sm h-8 aspect-square"><div class="flex items-center min-w-0 font-medium gap-1.5 justify-center"><div class="flex shrink-0 items-center justify-center size-4"><svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7999999999999998" stroke-linecap="round" stroke-linejoin="round" class="tabler-icon tabler-icon-copy "><path d="M7 7m0 2.667a2.667 2.667 0 0 1 2.667 -2.667h8.666a2.667 2.667 0 0 1 2.667 2.667v8.666a2.667 2.667 0 0 1 -2.667 2.667h-8.666a2.667 2.667 0 0 1 -2.667 -2.667z"></path><path d="M4.012 16.737a2.005 2.005 0 0 1 -1.012 -1.737v-10c0 -1.1 .9 -2 2 -2h10c.75 0 1.158 .385 1.5 1"></path></svg></div></div></button></div><div class="-mt-xl"><div><div data-testid="code-language-indicator" class="text-text-200 bg-background-300 py-xs px-sm inline-block rounded-br rounded-tl-[3px] font-thin">python</div></div><div class="pr-lg"><span style="font-size: inherit; font-family: inherit; background: transparent; color: rgb(197, 200, 198); border-radius: 3px; display: flex; line-height: 1.42857; overflow-x: auto; white-space: pre;"><code style="white-space: pre-wrap; font-size: inherit; font-family: inherit; line-height: 1.66667; padding: 8px;"><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"><span>!pip install ultralytics
</span></span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"></span></code></span></div></div></div></pre></div>
</li>
<li>
<p class="my-0"><strong>Start Training:</strong></p>
<ul class="marker:text-textOff list-disc">
<li>
<p class="my-0">We fine-tune a pre-trained YOLOv5 model (<code>yolov5l6u.pt</code>) on our custom dataset.</p>
</li>
<li>
<p class="my-0">Training command (CLI):</p>
<div class="w-full md:max-w-[90vw]"><pre class="not-prose w-full rounded font-mono text-sm font-extralight"><div class="codeWrapper text-textMainDark selection:text-super selection:bg-super/10 bg-offset dark:bg-offsetDark my-md relative flex flex-col rounded font-mono text-sm font-thin"><div class="translate-y-xs -translate-x-xs bottom-xl mb-xl sticky top-0 flex h-0 items-start justify-end"><button data-testid="copy-code-button" type="button" class="focus-visible:bg-offsetPlus dark:focus-visible:bg-offsetPlusDark hover:bg-offsetPlus text-textOff dark:text-textOffDark hover:text-textMain dark:hover:bg-offsetPlusDark dark:hover:text-textMainDark font-sans focus:outline-none outline-none outline-transparent transition duration-300 ease-out font-sans  select-none items-center relative group/button  justify-center text-center items-center rounded-full cursor-pointer active:scale-[0.97] active:duration-150 active:ease-outExpo origin-center whitespace-nowrap inline-flex text-sm h-8 aspect-square"><div class="flex items-center min-w-0 font-medium gap-1.5 justify-center"><div class="flex shrink-0 items-center justify-center size-4"><svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7999999999999998" stroke-linecap="round" stroke-linejoin="round" class="tabler-icon tabler-icon-copy "><path d="M7 7m0 2.667a2.667 2.667 0 0 1 2.667 -2.667h8.666a2.667 2.667 0 0 1 2.667 2.667v8.666a2.667 2.667 0 0 1 -2.667 2.667h-8.666a2.667 2.667 0 0 1 -2.667 -2.667z"></path><path d="M4.012 16.737a2.005 2.005 0 0 1 -1.012 -1.737v-10c0 -1.1 .9 -2 2 -2h10c.75 0 1.158 .385 1.5 1"></path></svg></div></div></button></div><div class="-mt-xl"><div><div data-testid="code-language-indicator" class="text-text-200 bg-background-300 py-xs px-sm inline-block rounded-br rounded-tl-[3px] font-thin">python</div></div><div class="pr-lg"><span style="font-size: inherit; font-family: inherit; background: transparent; color: rgb(197, 200, 198); border-radius: 3px; display: flex; line-height: 1.42857; overflow-x: auto; white-space: pre;"><code style="white-space: pre-wrap; font-size: inherit; font-family: inherit; line-height: 1.66667; padding: 8px;"><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"><span>!yolo task</span><span class="token token operator">=</span><span>detect mode</span><span class="token token operator">=</span><span>train model</span><span class="token token operator">=</span><span>yolov5l6u</span><span class="token token punctuation">.</span><span>pt data</span><span class="token token operator">=</span><span>Basketball</span><span class="token token operator">-</span><span>Players</span><span class="token token operator">-</span><span class="token token" style="color: rgb(222, 147, 95);">17</span><span class="token token operator">/</span><span>data</span><span class="token token punctuation">.</span><span>yaml epochs</span><span class="token token operator">=</span><span class="token token" style="color: rgb(222, 147, 95);">100</span><span> imgsz</span><span class="token token operator">=</span><span class="token token" style="color: rgb(222, 147, 95);">640</span><span> plots</span><span class="token token operator">=</span><span class="token token boolean">True</span><span> batch</span><span class="token token operator">=</span><span class="token token" style="color: rgb(222, 147, 95);">8</span><span>
</span></span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"></span></code></span></div></div></div></pre></div>
</li>
<li>
<p class="my-0">Or using the Python API:</p>
<div class="w-full md:max-w-[90vw]"><pre class="not-prose w-full rounded font-mono text-sm font-extralight"><div class="codeWrapper text-textMainDark selection:text-super selection:bg-super/10 bg-offset dark:bg-offsetDark my-md relative flex flex-col rounded font-mono text-sm font-thin"><div class="translate-y-xs -translate-x-xs bottom-xl mb-xl sticky top-0 flex h-0 items-start justify-end"><button data-testid="copy-code-button" type="button" class="focus-visible:bg-offsetPlus dark:focus-visible:bg-offsetPlusDark hover:bg-offsetPlus text-textOff dark:text-textOffDark hover:text-textMain dark:hover:bg-offsetPlusDark dark:hover:text-textMainDark font-sans focus:outline-none outline-none outline-transparent transition duration-300 ease-out font-sans  select-none items-center relative group/button  justify-center text-center items-center rounded-full cursor-pointer active:scale-[0.97] active:duration-150 active:ease-outExpo origin-center whitespace-nowrap inline-flex text-sm h-8 aspect-square"><div class="flex items-center min-w-0 font-medium gap-1.5 justify-center"><div class="flex shrink-0 items-center justify-center size-4"><svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7999999999999998" stroke-linecap="round" stroke-linejoin="round" class="tabler-icon tabler-icon-copy "><path d="M7 7m0 2.667a2.667 2.667 0 0 1 2.667 -2.667h8.666a2.667 2.667 0 0 1 2.667 2.667v8.666a2.667 2.667 0 0 1 -2.667 2.667h-8.666a2.667 2.667 0 0 1 -2.667 -2.667z"></path><path d="M4.012 16.737a2.005 2.005 0 0 1 -1.012 -1.737v-10c0 -1.1 .9 -2 2 -2h10c.75 0 1.158 .385 1.5 1"></path></svg></div></div></button></div><div class="-mt-xl"><div><div data-testid="code-language-indicator" class="text-text-200 bg-background-300 py-xs px-sm inline-block rounded-br rounded-tl-[3px] font-thin">python</div></div><div class="pr-lg"><span style="font-size: inherit; font-family: inherit; background: transparent; color: rgb(197, 200, 198); border-radius: 3px; display: flex; line-height: 1.42857; overflow-x: auto; white-space: pre;"><code style="white-space: pre-wrap; font-size: inherit; font-family: inherit; line-height: 1.66667; padding: 8px;"><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"><span class="token token" style="color: rgb(178, 148, 187); font-weight: bolder;">from</span><span> ultralytics </span><span class="token token" style="color: rgb(178, 148, 187); font-weight: bolder;">import</span><span> YOLO
</span></span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"><span>model </span><span class="token token operator">=</span><span> YOLO</span><span class="token token punctuation">(</span><span class="token token" style="color: rgb(181, 189, 104);">"yolov5l6u.pt"</span><span class="token token punctuation">)</span><span>
</span></span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"><span>model</span><span class="token token punctuation">.</span><span>train</span><span class="token token punctuation">(</span><span>data</span><span class="token token operator">=</span><span class="token token" style="color: rgb(181, 189, 104);">"Basketball-Players-17/data.yaml"</span><span class="token token punctuation">,</span><span> epochs</span><span class="token token operator">=</span><span class="token token" style="color: rgb(222, 147, 95);">100</span><span class="token token punctuation">,</span><span> imgsz</span><span class="token token operator">=</span><span class="token token" style="color: rgb(222, 147, 95);">640</span><span class="token token punctuation">,</span><span> batch</span><span class="token token operator">=</span><span class="token token" style="color: rgb(222, 147, 95);">8</span><span class="token token punctuation">)</span><span>
</span></span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"></span></code></span></div></div></div></pre></div>
</li>
</ul>
</li>
<li>
<p class="my-0"><strong>What Happens During Training:</strong></p>
<ul class="marker:text-textOff list-disc">
<li>
<p class="my-0"><strong>Forward pass:</strong> Model predicts bounding boxes and classes for each image in the train set.</p>
</li>
<li>
<p class="my-0"><strong>Loss calculation:</strong> Predictions are compared to ground-truth labels; loss is computed.</p>
</li>
<li>
<p class="my-0"><strong>Backpropagation:</strong> Model updates its internal weights to minimize loss.</p>
</li>
<li>
<p class="my-0"><strong>Epoch:</strong> One full pass through the training set.</p>
</li>
<li>
<p class="my-0"><strong>Validation:</strong> After each epoch, the model is evaluated on the validation set (no weights updated) to monitor generalization and prevent overfitting.</p>
</li>
<li>
<p class="my-0"><strong>Checkpoints:</strong> Model saves <code>best.pt</code> (best validation performance) and <code>last.pt</code> (most recent state).</p>
</li>
</ul>
</li>
</ul>
<h2 class="mb-2 mt-6 text-base font-[500] first:mt-0 md:text-lg dark:font-[475] [hr+&amp;]:mt-4" id=""><strong>3. Dataset Splits Explained</strong></h2>
<div class="group relative"><div class="w-full overflow-x-auto md:max-w-[90vw] border-borderMain/50 ring-borderMain/50 divide-borderMain/50 dark:divide-borderMainDark/50 dark:ring-borderMainDark/50 dark:border-borderMainDark/50 bg-transparent">
Split | Purpose | Used for...
-- | -- | --
train/ | Model learns from these images/labels | Weight updates (learning)
valid/ | Model is evaluated after each epoch | Hyperparameter tuning, monitoring
test/ | Final unbiased evaluation after training | Measuring real-world performance

</div><div class="px-two bg-background border-border shadow-subtle pointer-coarse:opacity-100 right-xs absolute bottom-0 flex gap-2 rounded-lg border py-px opacity-0 transition-opacity group-hover:opacity-100"><div style="opacity: 1;"><button aria-label="Download CSV" type="button" class="focus-visible:bg-offsetPlus dark:focus-visible:bg-offsetPlusDark text-text-200 hover:text-text font-sans focus:outline-none outline-none outline-transparent transition duration-300 ease-out font-sans  select-none items-center relative group/button  justify-center text-center items-center rounded-lg cursor-pointer active:scale-[0.97] active:duration-150 active:ease-outExpo origin-center whitespace-nowrap inline-flex text-xs h-6 aspect-[9/8]" data-state="closed"><div class="flex items-center min-w-0 font-medium gap-1 justify-center"><div class="flex shrink-0 items-center justify-center size-3.5"><svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7142857142857142" stroke-linecap="round" stroke-linejoin="round" class="tabler-icon tabler-icon-download "><path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2 -2v-2"></path><path d="M7 11l5 5l5 -5"></path><path d="M12 4l0 12"></path></svg></div></div></button></div></div></div>
<ul class="marker:text-textOff list-disc">
<li>
<p class="my-0"><strong>Labels:</strong> Each image has a <code>.txt</code> file with one line per object:<br>
<code>class_id center_x center_y width height</code></p>
</li>
</ul>
<h2 class="mb-2 mt-6 text-base font-[500] first:mt-0 md:text-lg dark:font-[475] [hr+&amp;]:mt-4" id=""><strong>4. Training Environment &amp; Resource Management</strong></h2>
<ul class="marker:text-textOff list-disc">
<li>
<p class="my-0"><strong>Cloud Notebook:</strong> Training is performed in a persistent cloud notebook (e.g., Lightning AI Studio).</p>
</li>
<li>
<p class="my-0"><strong>Hardware:</strong> Start on CPU for setup, switch to GPU for training for faster computation.</p>
</li>
<li>
<p class="my-0"><strong>Persistence:</strong> All files, models, and notebooks are saved automatically between sessions and hardware switches.</p>
</li>
<li>
<p class="my-0"><strong>Credits:</strong> Only charged for active compute time (CPU/GPU); sleeping the Studio stops credit usage.</p>
</li>
</ul>
<h2 class="mb-2 mt-6 text-base font-[500] first:mt-0 md:text-lg dark:font-[475] [hr+&amp;]:mt-4" id=""><strong>5. Model Output</strong></h2>
<ul class="marker:text-textOff list-disc">
<li>
<p class="my-0"><strong>After training completes:</strong></p>
<ul class="marker:text-textOff list-disc">
<li>
<p class="my-0"><code>best.pt</code> — Model weights with the best validation performance.</p>
</li>
<li>
<p class="my-0"><code>last.pt</code> — Model weights at the last epoch.</p>
</li>
<li>
<p class="my-0">Training logs, plots, and metrics for analysis.</p>
</li>
</ul>
</li>
</ul>
<h2 class="mb-2 mt-6 text-base font-[500] first:mt-0 md:text-lg dark:font-[475] [hr+&amp;]:mt-4" id=""><strong>6. Summary Flow</strong></h2>
<div class="w-full md:max-w-[90vw]"><pre class="not-prose w-full rounded font-mono text-sm font-extralight"><div class="codeWrapper text-textMainDark selection:text-super selection:bg-super/10 bg-offset dark:bg-offsetDark my-md relative flex flex-col rounded font-mono text-sm font-thin"><div class="translate-y-xs -translate-x-xs bottom-xl mb-xl sticky top-0 flex h-0 items-start justify-end"><button data-testid="copy-code-button" type="button" class="focus-visible:bg-offsetPlus dark:focus-visible:bg-offsetPlusDark hover:bg-offsetPlus text-textOff dark:text-textOffDark hover:text-textMain dark:hover:bg-offsetPlusDark dark:hover:text-textMainDark font-sans focus:outline-none outline-none outline-transparent transition duration-300 ease-out font-sans  select-none items-center relative group/button  justify-center text-center items-center rounded-full cursor-pointer active:scale-[0.97] active:duration-150 active:ease-outExpo origin-center whitespace-nowrap inline-flex text-sm h-8 aspect-square"><div class="flex items-center min-w-0 font-medium gap-1.5 justify-center"><div class="flex shrink-0 items-center justify-center size-4"><svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7999999999999998" stroke-linecap="round" stroke-linejoin="round" class="tabler-icon tabler-icon-copy "><path d="M7 7m0 2.667a2.667 2.667 0 0 1 2.667 -2.667h8.666a2.667 2.667 0 0 1 2.667 2.667v8.666a2.667 2.667 0 0 1 -2.667 2.667h-8.666a2.667 2.667 0 0 1 -2.667 -2.667z"></path><path d="M4.012 16.737a2.005 2.005 0 0 1 -1.012 -1.737v-10c0 -1.1 .9 -2 2 -2h10c.75 0 1.158 .385 1.5 1"></path></svg></div></div></button></div><div class="-mt-xl"><div><div data-testid="code-language-indicator" class="text-text-200 bg-background-300 py-xs px-sm inline-block rounded-br rounded-tl-[3px] font-thin">text</div></div><div class="pr-lg"><span style="font-size: inherit; font-family: inherit; background: transparent; color: rgb(197, 200, 198); border-radius: 3px; display: flex; line-height: 1.42857; overflow-x: auto; white-space: pre;"><code style="white-space: pre-wrap; font-size: inherit; font-family: inherit; line-height: 1.66667; padding: 8px;"><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"><span>graph TD
</span></span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;">    A[Download Dataset from Roboflow] --&gt; B[Prepare Data in YOLO Format]
</span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;">    B --&gt; C[Install Ultralytics YOLO]
</span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;">    C --&gt; D[Start Training on GPU]
</span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;">    D --&gt; E[Model Learns from Train Set]
</span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;">    D --&gt; F[Model Evaluated on Validation Set]
</span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;">    E --&gt; G[Save Checkpoints (best.pt, last.pt)]
</span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;">    F --&gt; G
</span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;">    G --&gt; H[Final Evaluation on Test Set]
</span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;">    H --&gt; I[Export Custom YOLO Model]
</span><span style="opacity: 1; font-size: inherit; line-height: 1.42857; color: rgb(197, 200, 198); background-color: transparent; flex-shrink: 0; padding: 8px; text-align: right; user-select: none;"></span></code></span></div></div></div></pre></div>
<h2 class="mb-2 mt-6 text-base font-[500] first:mt-0 md:text-lg dark:font-[475] [hr+&amp;]:mt-4" id=""><strong>References</strong></h2>
<ul class="marker:text-textOff list-disc">
<li>
<p class="my-0"><a rel="nofollow noopener" class="break-word hover:text-super hover:decoration-super underline decoration-from-font underline-offset-1 transition-all duration-300" target="_blank" href="https://github.com/ultralytics/yolov5/wiki/Train-Custom-Data">Ultralytics YOLOv5 Custom Training Guide</a><a rel="nofollow noopener" class="citation ml-xs inline" data-state="closed" aria-label="Train Custom Data · ultralytics/yolov5 Wiki - GitHub" target="_blank" href="https://github.com/ultralytics/yolov5/wiki/Train-Custom-Data"><span class="relative select-none whitespace-nowrap align-middle -top-px font-sans text-base text-textMain dark:text-textMainDark selection:bg-super/50 selection:text-textMain dark:selection:bg-super/10 dark:selection:text-super"><span class="min-w-[1rem] cursor-pointer rounded-[0.3125rem] text-center align-middle font-mono text-[0.6rem] tabular-nums py-[0.1875rem] px-[0.3rem] hover:bg-super dark:hover:text-backgroundDark cursor-pointer hover:text-white border-borderMain/50 ring-borderMain/50 divide-borderMain/50 dark:divide-borderMainDark/50 dark:ring-borderMainDark/50 dark:border-borderMainDark/50 bg-offsetPlus">1</span></span></a><a rel="nofollow noopener" class="citation ml-xs inline" data-state="closed" aria-label="ultralytics/docs/en/yolov5/tutorials/train_custom_data.md at main" target="_blank" href="https://github.com/ultralytics/ultralytics/blob/main/docs/en/yolov5/tutorials/train_custom_data.md"><span class="relative select-none whitespace-nowrap align-middle -top-px font-sans text-base text-textMain dark:text-textMainDark selection:bg-super/50 selection:text-textMain dark:selection:bg-super/10 dark:selection:text-super"><span class="min-w-[1rem] cursor-pointer rounded-[0.3125rem] text-center align-middle font-mono text-[0.6rem] tabular-nums py-[0.1875rem] px-[0.3rem] hover:bg-super dark:hover:text-backgroundDark cursor-pointer hover:text-white border-borderMain/50 ring-borderMain/50 divide-borderMain/50 dark:divide-borderMainDark/50 dark:ring-borderMainDark/50 dark:border-borderMainDark/50 bg-offsetPlus">2</span></span></a><a rel="nofollow noopener" class="citation ml-xs inline" data-state="closed" aria-label="Train Custom Data · ultralytics/yolov5 Wiki - GitHub" target="_blank" href="https://github.com/ultralytics/yolov5/wiki/Train-Custom-Data/b8cf12a92994b96f7454dc9a4f6b289f78fb9e64"><span class="relative select-none whitespace-nowrap align-middle -top-px font-sans text-base text-textMain dark:text-textMainDark selection:bg-super/50 selection:text-textMain dark:selection:bg-super/10 dark:selection:text-super"><span class="min-w-[1rem] cursor-pointer rounded-[0.3125rem] text-center align-middle font-mono text-[0.6rem] tabular-nums py-[0.1875rem] px-[0.3rem] hover:bg-super dark:hover:text-backgroundDark cursor-pointer hover:text-white border-borderMain/50 ring-borderMain/50 divide-borderMain/50 dark:divide-borderMainDark/50 dark:ring-borderMainDark/50 dark:border-borderMainDark/50 bg-offsetPlus">3</span></span></a></p>
</li>
<li>
<p class="my-0"><a rel="nofollow noopener" class="break-word hover:text-super hover:decoration-super underline decoration-from-font underline-offset-1 transition-all duration-300" target="_blank" href="https://www.v7labs.com/blog/yolo-object-detection">YOLO Object Detection Overview</a><a rel="nofollow noopener" class="citation ml-xs inline" data-state="closed" aria-label="YOLO Algorithm for Object Detection Explained [+Examples] - V7 Labs" target="_blank" href="https://www.v7labs.com/blog/yolo-object-detection"><span class="relative select-none whitespace-nowrap align-middle -top-px font-sans text-base text-textMain dark:text-textMainDark selection:bg-super/50 selection:text-textMain dark:selection:bg-super/10 dark:selection:text-super"><span class="min-w-[1rem] cursor-pointer rounded-[0.3125rem] text-center align-middle font-mono text-[0.6rem] tabular-nums py-[0.1875rem] px-[0.3rem] hover:bg-super dark:hover:text-backgroundDark cursor-pointer hover:text-white border-borderMain/50 ring-borderMain/50 divide-borderMain/50 dark:divide-borderMainDark/50 dark:ring-borderMainDark/50 dark:border-borderMainDark/50 bg-offsetPlus">4</span></span></a></p>
</li>
<li>
<p class="my-0"><a rel="nofollow noopener" class="break-word hover:text-super hover:decoration-super underline decoration-from-font underline-offset-1 transition-all duration-300" target="_blank" href="https://docs.ultralytics.com/">Ultralytics Official Documentation</a><a rel="nofollow noopener" class="citation ml-xs inline" data-state="closed" aria-label="Home - Ultralytics YOLO Docs" target="_blank" href="https://docs.ultralytics.com/"><span class="relative select-none whitespace-nowrap align-middle -top-px font-sans text-base text-textMain dark:text-textMainDark selection:bg-super/50 selection:text-textMain dark:selection:bg-super/10 dark:selection:text-super"><span class="min-w-[1rem] cursor-pointer rounded-[0.3125rem] text-center align-middle font-mono text-[0.6rem] tabular-nums py-[0.1875rem] px-[0.3rem] hover:bg-super dark:hover:text-backgroundDark cursor-pointer hover:text-white border-borderMain/50 ring-borderMain/50 divide-borderMain/50 dark:divide-borderMainDark/50 dark:ring-borderMainDark/50 dark:border-borderMainDark/50 bg-offsetPlus">5</span></span></a></p>
</li>
</ul>
<p class="my-0"><strong>In summary:</strong><br>
You downloaded a labeled basketball dataset, fine-tuned a pre-trained YOLOv5 model using it, and managed your training in a cloud notebook environment. The model learns by comparing its predictions to ground-truth labels, updating its weights via backpropagation, and is validated on a separate set to ensure generalization. All results, code, and models are saved for future use.</p><span class="mt-md block"></span>
<p class="my-0"><em>Feel free to copy and adapt this summary for your GitHub Wiki or README!</em></p></div></div><ol><li><a href="https://github.com/ultralytics/yolov5/wiki/Train-Custom-Data">https://github.com/ultralytics/yolov5/wiki/Train-Custom-Data</a></li><li><a href="https://github.com/ultralytics/ultralytics/blob/main/docs/en/yolov5/tutorials/train_custom_data.md">https://github.com/ultralytics/ultralytics/blob/main/docs/en/yolov5/tutorials/train_custom_data.md</a></li><li><a href="https://github.com/ultralytics/yolov5/wiki/Train-Custom-Data/b8cf12a92994b96f7454dc9a4f6b289f78fb9e64">https://github.com/ultralytics/yolov5/wiki/Train-Custom-Data/b8cf12a92994b96f7454dc9a4f6b289f78fb9e64</a></li><li><a href="https://www.v7labs.com/blog/yolo-object-detection">https://www.v7labs.com/blog/yolo-object-detection</a></li><li><a href="https://docs.ultralytics.com/">https://docs.ultralytics.com</a></li><li><a href="https://pplx-res.cloudinary.com/image/private/user_uploads/39283233/95a440ec-4bb3-4ad4-a695-326b91d7c96a/image.jpg">https://pplx-res.cloudinary.com/image/private/user_uploads/39283233/95a440ec-4bb3-4ad4-a695-326b91d7c96a/image.jpg</a></li><li><a href="https://github.com/ultralytics/yolov5/wiki/Tips-for-Best-Training-Results">https://github.com/ultralytics/yolov5/wiki/Tips-for-Best-Training-Results</a></li><li><a href="https://github.com/ultralytics/ultralytics">https://github.com/ultralytics/ultralytics</a></li><li><a href="https://github.com/ultralytics/yolov5/issues/11334">https://github.com/ultralytics/yolov5/issues/11334</a></li><li><a href="https://scribehow.com/library/github-wiki">https://scribehow.com/library/github-wiki</a></li><li><a href="https://docs.github.com/en/communities/documenting-your-project-with-wikis/adding-or-editing-wiki-pages">https://docs.github.com/en/communities/documenting-your-project-with-wikis/adding-or-editing-wiki-pages</a></li><li><a href="https://github.com/ultralytics/yolov5/wiki">https://github.com/ultralytics/yolov5/wiki</a></li><li><a href="https://github.com/ultralytics/yolov5/issues/6998">https://github.com/ultralytics/yolov5/issues/6998</a></li><li><a href="https://docs.github.com/en/communities/documenting-your-project-with-wikis">https://docs.github.com/en/communities/documenting-your-project-with-wikis</a></li><li><a href="https://www.reddit.com/r/github/comments/6m06xv/examples_of_good_github_wikis/">https://www.reddit.com/r/github/comments/6m06xv/examples_of_good_github_wikis/</a></li><li><a href="https://github.com/ultralytics/ultralytics/issues/189">https://github.com/ultralytics/ultralytics/issues/189</a></li><li><a href="https://get.almanac.io/blog/github-wiki-examples-templates">https://get.almanac.io/blog/github-wiki-examples-templates</a></li><li><a href="https://softwareengineering.stackexchange.com/questions/415105/documenting-a-project-in-a-readme-md-and-in-a-wiki-page">https://softwareengineering.stackexchange.com/questions/415105/documenting-a-project-in-a-readme-md-and-in-a-wiki-page</a></li><li><a href="https://github.com/ultralytics/yolov5/issues/11155">https://github.com/ultralytics/yolov5/issues/11155</a></li><li><a href="https://www.reddit.com/r/MachineLearning/comments/kucdk9/d_how_to_organize_deep_learning_projects_on_github/">https://www.reddit.com/r/MachineLearning/comments/kucdk9/d_how_to_organize_deep_learning_projects_on_github/</a></li><li><a href="https://github.com/ultralytics/ultralytics/blob/main/docs/en/guides/model-training-tips.md">https://github.com/ultralytics/ultralytics/blob/main/docs/en/guides/model-training-tips.md</a></li></ol></body></html><!--EndFragment-->
</body>
</html>Certainly! Here’s a **GitHub Wiki-compatible summary** of your YOLOv5 custom training workflow, formatted in Markdown for easy copy-paste to your wiki or README.

# Custom YOLOv5 Model Training Workflow

This page documents the step-by-step process for fine-tuning a YOLOv5 object detection model using a custom basketball player dataset from Roboflow, running in a cloud notebook environment (Lightning AI Studio or similar).

## **Overview**

We fine-tune a pre-trained YOLOv5 model on a basketball player detection dataset. The process includes dataset preparation, model training, validation, and evaluation. All code and data management is performed in a Jupyter notebook environment.

## **1. Dataset Preparation**

- **Source:** Dataset is hosted and managed on [[Roboflow](https://roboflow.com/)](https://roboflow.com/).
- **Download:** Use the Roboflow API to download the dataset in YOLOv5 format.


Sample Download Code (Jupyter Notebook)

```python
!pip install roboflow

from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("workspace-5ujvu").project("basketball-players-fy4c2-vfsuv")
version = project.version(17)
dataset = version.download("yolov5")
```


- **Dataset Structure:**  
  After download, the dataset contains three main folders:
  ```
  Basketball-Players-17/
    ├── train/
    ├── valid/
    └── test/
  ```
  Each subfolder contains:
    - `images/` — JPEG/PNG images.
    - `labels/` — Text files with YOLO-format bounding box annotations.

- **YOLO Label Format:**  
  Each `.txt` label file contains lines like:
  ```
  class_id center_x center_y width height
  ```
  All coordinates are normalized (values between 0 and 1). Multiple lines = multiple objects per image.

## **2. Model Training**

- **Install YOLOv5 (Ultralytics) Library:**
  ```python
  !pip install ultralytics
  ```

- **Start Training:**
  - We fine-tune a pre-trained YOLOv5 model (`yolov5l6u.pt`) on our custom dataset.
  - Training command (CLI):
    ```python
    !yolo task=detect mode=train model=yolov5l6u.pt data=Basketball-Players-17/data.yaml epochs=100 imgsz=640 plots=True batch=8
    ```
  - Or using the Python API:
    ```python
    from ultralytics import YOLO
    model = YOLO("yolov5l6u.pt")
    model.train(data="Basketball-Players-17/data.yaml", epochs=100, imgsz=640, batch=8)
    ```

- **What Happens During Training:**
  - **Forward pass:** Model predicts bounding boxes and classes for each image in the train set.
  - **Loss calculation:** Predictions are compared to ground-truth labels; loss is computed.
  - **Backpropagation:** Model updates its internal weights to minimize loss.
  - **Epoch:** One full pass through the training set.
  - **Validation:** After each epoch, the model is evaluated on the validation set (no weights updated) to monitor generalization and prevent overfitting.
  - **Checkpoints:** Model saves `best.pt` (best validation performance) and `last.pt` (most recent state).

## **3. Dataset Splits Explained**

| Split      | Purpose                                   | Used for...                      |
|------------|-------------------------------------------|----------------------------------|
| `train/`   | Model learns from these images/labels     | Weight updates (learning)        |
| `valid/`   | Model is evaluated after each epoch       | Hyperparameter tuning, monitoring|
| `test/`    | Final unbiased evaluation after training  | Measuring real-world performance |

- **Labels:** Each image has a `.txt` file with one line per object:  
  `class_id center_x center_y width height`

## **4. Training Environment & Resource Management**

- **Cloud Notebook:** Training is performed in a persistent cloud notebook (e.g., Lightning AI Studio).
- **Hardware:** Start on CPU for setup, switch to GPU for training for faster computation.
- **Persistence:** All files, models, and notebooks are saved automatically between sessions and hardware switches.
- **Credits:** Only charged for active compute time (CPU/GPU); sleeping the Studio stops credit usage.

## **5. Model Output**

- **After training completes:**
  - `best.pt` — Model weights with the best validation performance.
  - `last.pt` — Model weights at the last epoch.
  - Training logs, plots, and metrics for analysis.

## **6. Summary Flow**

```mermaid
graph TD
    A[Download Dataset from Roboflow] --> B[Prepare Data in YOLO Format]
    B --> C[Install Ultralytics YOLO]
    C --> D[Start Training on GPU]
    D --> E[Model Learns from Train Set]
    D --> F[Model Evaluated on Validation Set]
    E --> G[Save Checkpoints (best.pt, last.pt)]
    F --> G
    G --> H[Final Evaluation on Test Set]
    H --> I[Export Custom YOLO Model]
```

## **References**

- [[Ultralytics YOLOv5 Custom Training Guide](https://github.com/ultralytics/yolov5/wiki/Train-Custom-Data)](https://github.com/ultralytics/yolov5/wiki/Train-Custom-Data)[[1](https://github.com/ultralytics/yolov5/wiki/Train-Custom-Data)][[2](https://github.com/ultralytics/ultralytics/blob/main/docs/en/yolov5/tutorials/train_custom_data.md)][[3](https://github.com/ultralytics/yolov5/wiki/Train-Custom-Data/b8cf12a92994b96f7454dc9a4f6b289f78fb9e64)]
- [[YOLO Object Detection Overview](https://www.v7labs.com/blog/yolo-object-detection)](https://www.v7labs.com/blog/yolo-object-detection)[[4](https://www.v7labs.com/blog/yolo-object-detection)]
- [[Ultralytics Official Documentation](https://docs.ultralytics.com/)](https://docs.ultralytics.com)[[5](https://docs.ultralytics.com/)]

**In summary:**  
You downloaded a labeled basketball dataset, fine-tuned a pre-trained YOLOv5 model using it, and managed your training in a cloud notebook environment. The model learns by comparing its predictions to ground-truth labels, updating its weights via backpropagation, and is validated on a separate set to ensure generalization. All results, code, and models are saved for future use.

*Feel free to copy and adapt this summary for your GitHub Wiki or README!*

[1] https://github.com/ultralytics/yolov5/wiki/Train-Custom-Data
[2] https://github.com/ultralytics/ultralytics/blob/main/docs/en/yolov5/tutorials/train_custom_data.md
[3] https://github.com/ultralytics/yolov5/wiki/Train-Custom-Data/b8cf12a92994b96f7454dc9a4f6b289f78fb9e64
[4] https://www.v7labs.com/blog/yolo-object-detection
[5] https://docs.ultralytics.com/
[6] https://pplx-res.cloudinary.com/image/private/user_uploads/39283233/95a440ec-4bb3-4ad4-a695-326b91d7c96a/image.jpg
[7] https://github.com/ultralytics/yolov5/wiki/Tips-for-Best-Training-Results
[8] https://github.com/ultralytics/ultralytics
[9] https://github.com/ultralytics/yolov5/issues/11334
[10] https://scribehow.com/library/github-wiki
[11] https://docs.github.com/en/communities/documenting-your-project-with-wikis/adding-or-editing-wiki-pages
[12] https://github.com/ultralytics/yolov5/wiki
[13] https://github.com/ultralytics/yolov5/issues/6998
[14] https://docs.github.com/en/communities/documenting-your-project-with-wikis
[15] https://www.reddit.com/r/github/comments/6m06xv/examples_of_good_github_wikis/
[16] https://github.com/ultralytics/ultralytics/issues/189
[17] https://get.almanac.io/blog/github-wiki-examples-templates
[18] https://softwareengineering.stackexchange.com/questions/415105/documenting-a-project-in-a-readme-md-and-in-a-wiki-page
[19] https://github.com/ultralytics/yolov5/issues/11155
[20] https://www.reddit.com/r/MachineLearning/comments/kucdk9/d_how_to_organize_deep_learning_projects_on_github/
[21] https://github.com/ultralytics/ultralytics/blob/main/docs/en/guides/model-training-tips.md