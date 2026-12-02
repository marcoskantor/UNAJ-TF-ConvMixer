"""Genera notebooks/replica_convmixer.ipynb (markdown + código). Uso: python construir_notebook.py"""
from pathlib import Path

import nbformat

RAIZ = Path(__file__).resolve().parent.parent
C = []

def md(s): C.append(nbformat.v4.new_markdown_cell(s.strip("\n")))
def code(s): C.append(nbformat.v4.new_code_cell(s.strip("\n")))

md(r"""
# Réplica de *Patches Are All You Need?* (ConvMixer) en CIFAR-10

**Doctorado en Ciencia y Tecnología, UNAJ · Curso: Aprendizaje Automático · Trabajo Final Integrador**
Marcos David Kantor · Docentes: Dr. Ing. Martín Morales y Dr. Ing. Marcelo Cappelletti · 2026

Artículo analizado: Trockman, A. y Kolter, J. Z. (2023). Patches are all you need? *Transactions on Machine Learning Research*. https://doi.org/10.48550/arXiv.2201.09792

Este notebook es el código de la réplica que pide la consigna. Lo acompañan el informe (`informe/`), donde está el
análisis completo con las derivaciones, y el paper (`paper/`). Lo organicé en el orden de un proceso de aprendizaje
automático tal como lo vimos en la cursada: datos y preprocesamiento, modelo, entrenamiento, evaluación y análisis de
resultados. Al final agregué dos secciones propias: la verificación numérica de las fórmulas del informe y el análisis
estadístico de las diferencias.

**La pregunta del artículo.** Los *Vision Transformers* (ViT) cortan la imagen en parches y los procesan con
autoatención. Los autores se preguntan si el buen desempeño se debe a la atención o a la representación en parches, y
para separarlos proponen el ConvMixer: conserva los parches y el diseño isotrópico del ViT, pero reemplaza la atención
por convoluciones.

**Qué replico.** El experimento de CIFAR-10 del Apéndice B, a dos escalas:

| Escala | Hardware | Modelo | Épocas | Para qué |
|---|---|---|---|---|
| reducida | CPU propia, 8 núcleos | ConvMixer-128/8 y ablaciones de $k$ y $p$, ResNet | 10 | ablaciones y comparación con modelos de la cursada |
| del artículo | GPU T4 (Colab y Kaggle) | ConvMixer-256/8, $k=5$, $p=2$ | 100 y 200 | ver si se alcanza el valor publicado |

Los modelos de la cursada que uso como referencia son la regresión lineal resuelta por seudoinversa (Clase 2), el
perceptrón (Clase 3), el perceptrón multicapa entrenado por descenso por gradiente (Clases 3 y 4) y las CNN (Clase 6).
Agrego la máquina de aprendizaje extremo (ELM) de Huang et al. (2006) porque es un caso intermedio interesante: tiene
una capa oculta no lineal, pero no se entrena por gradiente.

**Cómo ejecutarlo.** Funciona en Google Colab o en una copia local del repositorio
<https://github.com/marcoskantor/UNAJ-TF-ConvMixer>. La primera celda busca la carpeta del proyecto y, si está en Colab
y no la encuentra, clona el repositorio. Hay tres modos:

* `MODO = "resultados"` (por defecto): no entrena; lee las corridas guardadas en `results/` y rehace tablas y figuras. Tarda uno o dos minutos (la mayor parte es descargar CIFAR-10).
* `MODO = "rapido"`: entrena todo con 5 000 imágenes y una época, para comprobar que el código corre (unos 10 minutos en CPU).
* `MODO = "completo"`: repite los experimentos de la escala reducida (unas 5 horas en CPU; bastante menos con GPU).

**Notación.** $X\in\mathbb{R}^{c\times n\times n}$ es una imagen ($c=3$ canales, $n=32$); $h$ es el ancho (canales internos),
$d$ la profundidad (cantidad de bloques), $p$ el tamaño de parche y $k$ el tamaño del núcleo de la convolución
*depthwise*. Un ConvMixer se nombra ConvMixer-$h$/$d$.
""")

code(r'''
# Configuración del entorno. MODO elige si se entrena o se leen los resultados guardados.
MODO = "resultados"   # "resultados" | "rapido" | "completo"

import sys, os, json, time, subprocess
from pathlib import Path

def buscar_raiz():
    """Carpeta del proyecto: la que tiene src/ y config.json (busca hacia arriba desde la actual)."""
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "src").exists() and (p / "config.json").exists():
            return p
    return None

RAIZ = buscar_raiz()
if RAIZ is None:   # típico de Colab: el notebook se abre solo, sin el resto del proyecto
    destino = Path("/content/UNAJ-TF-ConvMixer") if Path("/content").exists() else Path.cwd() / "UNAJ-TF-ConvMixer"
    if not destino.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/marcoskantor/UNAJ-TF-ConvMixer.git", str(destino)], check=True)
    RAIZ = destino
sys.path.insert(0, str(RAIZ / "src"))

import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as Fn
from datos import cargar_cifar10, normalizar, CLASES
from modelos import ConvMixer, ResNetChica, MLP, params_convmixer, contar_parametros, pinv_ridge, ELM
from entrenamiento import Config, entrenar, evaluar, throughput
import experimentos as E

CFG = json.loads((RAIZ / "config.json").read_text(encoding="utf8"))
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
print("carpeta del proyecto:", RAIZ)
print("torch", torch.__version__, "| GPU disponible:", torch.cuda.is_available(), "| modo:", MODO)
''')

md(r"""
Todos los hiperparámetros están en `config.json` y las semillas están fijas. Lo hice así para que cualquier número del
informe se pueda rastrear hasta una línea de configuración, que es la condición mínima para que otra persona pueda
repetir el experimento.

## 1. Datos y preprocesamiento

**CIFAR-10** (Krizhevsky, 2009): 60 000 imágenes RGB de $32\times32$ en 10 clases balanceadas, 50 000 de entrenamiento y
10 000 de prueba. La primera vez se descarga de una copia en Hugging Face (`uoft-cs/cifar10`, las mismas imágenes; el
servidor de la página oficial <https://www.cs.toronto.edu/~kriz/cifar-10.html> a veces es muy lento) y, si falla, del
original. Se lee sin `torchvision` (`src/datos.py`); verifiqué que ambas fuentes dan exactamente los mismos arreglos.

**Partición.** De las 50 000 imágenes de entrenamiento separo 5 000 como validación con semilla fija. El conjunto de
prueba se usa una sola vez, al final. Es la separación que vimos en la cursada: el test estima cómo generaliza el modelo
a datos nuevos, y si lo uso para tomar decisiones deja de ser una estimación honesta. El artículo, en cambio, no
informa un conjunto de validación.

**Normalización.** Cada canal se estandariza con la media y el desvío del entrenamiento:
$$x'_{c,i,j}=\frac{x_{c,i,j}/255-\mu_c}{\sigma_c},\qquad \mu=(0{,}491;\,0{,}482;\,0{,}447),\quad \sigma=(0{,}247;\,0{,}244;\,0{,}262).$$
Es la versión para color de dividir por 255 que hicimos con MNIST: deja las entradas en una escala comparable para que
el descenso por gradiente no avance mucho más rápido en una dirección que en otra.

**Aumentación de datos** (sólo en entrenamiento): escalado aleatorio, recorte con relleno y espejo horizontal. Según la
Tabla 3 del artículo, el escalado es la aumentación que más pesa en CIFAR-10.
""")

code(r"""
x_tr, y_tr, x_te, y_te = cargar_cifar10()
print("entrenamiento:", x_tr.shape, "| prueba:", x_te.shape)
print("imágenes por clase en entrenamiento:", np.bincount(y_tr))

# dos ejemplos de cada clase
fig, axs = plt.subplots(2, 10, figsize=(12, 2.8))
for c in range(10):
    for f in range(2):
        axs[f, c].imshow(x_tr[np.flatnonzero(y_tr == c)[f]]); axs[f, c].axis("off")
    axs[0, c].set_title(CLASES[c], fontsize=9)
plt.show()
""")

md(r"""
**Lectura.** Hay exactamente 5 000 imágenes por clase, así que la exactitud es una métrica adecuada. Con clases
desbalanceadas (como en muchos problemas médicos, incluido el de mi tesis sobre inestabilidad espinal) habría que mirar
precisión, sensibilidad y F1 por clase, como vimos en la Clase 5; igual las calculo en la Sección 8.2. Con $32\times32$
píxeles algunos objetos cuestan de reconocer a simple vista, y ya se puede anticipar que gato y perro van a ser difíciles
de separar.

## 2. El modelo

`src/modelos.py` transcribe la Fig. 7 del artículo:

```python
def ConvMixer(dim, depth, kernel_size=9, patch_size=7, n_classes=1000):
    return nn.Sequential(
        nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size), nn.GELU(), nn.BatchNorm2d(dim),
        *[nn.Sequential(
            Residual(nn.Sequential(nn.Conv2d(dim, dim, kernel_size, groups=dim, padding="same"),
                                   nn.GELU(), nn.BatchNorm2d(dim))),
            nn.Conv2d(dim, dim, kernel_size=1), nn.GELU(), nn.BatchNorm2d(dim)) for i in range(depth)],
        nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(dim, n_classes))
```

En ecuaciones, con $\sigma=\mathrm{GELU}$ y BN la normalización por lotes:

$$z_0=\mathrm{BN}\big(\sigma\{\mathrm{Conv}_{p\times p,\ \text{paso } p}(X)\}\big)\qquad\text{(embebido de parches)}$$
$$z'_\ell=\mathrm{BN}\big(\sigma\{\mathrm{DW}_{k\times k}(z_{\ell-1})\}\big)+z_{\ell-1}\qquad\text{(mezcla espacial, con residual)}$$
$$z_\ell=\mathrm{BN}\big(\sigma\{\mathrm{PW}_{1\times1}(z'_\ell)\}\big),\quad \ell=1,\dots,d\qquad\text{(mezcla entre canales)}$$

y al final un *pooling* promedio global y una capa lineal con softmax.

* El **embebido de parches** es una convolución con núcleo y paso iguales a $p$. Usando la fórmula de tamaño de salida de
  la Clase 6, $H'=\lfloor (H-K+2P)/S\rfloor+1$, con $K=S=p$ y $P=0$ queda $H'=32/p$: con $p=2$ la representación interna es de $16\times16$.
* La **depthwise** (`groups=dim`) aplica un filtro $k\times k$ distinto a cada canal: mezcla posiciones, no canales.
* La **pointwise** ($1\times1$) es una capa densa aplicada en cada posición: mezcla canales, no posiciones.
* No hay *pooling* intermedio: la resolución $32/p$ y el ancho $h$ no cambian en los $d$ bloques. Eso es lo que el
  artículo llama diseño **isotrópico**, a diferencia de la CNN piramidal que vimos en la Clase 6, donde el *pooling* reduce a la mitad el mapa en cada etapa.

**Primera verificación: el conteo de parámetros.** Antes de entrenar compruebo que el modelo es el del artículo. Con el
mismo razonamiento de la Clase 6 (pesos del filtro más un sesgo por filtro) y sumando los dos parámetros de BatchNorm
por canal, se llega a la ec. 4 del artículo (la derivación paso a paso está en el informe, Sección 4.4):
$$\#\theta=h\,[\,d\,(k^2+h+6)+c\,p^2+n_{cl}+3\,]+n_{cl}.$$
""")

code(r"""
for h, d, k, p in [(256, 8, 9, 1), (256, 8, 9, 2), (256, 8, 3, 2), (128, 8, 9, 2), (128, 8, 3, 2), (128, 8, 9, 4)]:
    m = ConvMixer(h, d, k, p, 10)
    print(f"ConvMixer-{h}/{d} k={k} p={p}:  PyTorch = {contar_parametros(m):>8,}   ec. 4   = {params_convmixer(h, d, k, p):>8,}")
print("ResNet (32-64-128):", f"{contar_parametros(ResNetChica((32, 64, 128))):,}", "parámetros")
""")

md(r"""
**Lectura.** La fórmula y PyTorch coinciden en todas las configuraciones, incluida la de 709 k de la Tabla 4 del
artículo. El término que domina es $d\,h^2$, que corresponde a las convoluciones $1\times1$; por eso pasar de $h=256$ a
$h=128$ divide los parámetros por algo más de tres, mientras que agrandar $k$ casi no los cambia. El parche $p$ tampoco
cambia los parámetros, pero cambia mucho el cómputo, porque la cantidad de posiciones internas es $(32/p)^2$ (Sección 3).

## 3. Verificación numérica de las derivaciones del informe

En el informe derivo varias propiedades del modelo que el artículo enuncia sin demostrar. En esta sección las compruebo
con PyTorch sin entrenar nada; si alguna no se cumpliera, la derivación o la implementación estaría mal.

### 3.1 El embebido de parches es una proyección lineal de parches

Con núcleo $p\times p$, paso $p$ y sin relleno, las ventanas no se superponen y cada posición de salida depende de un
único parche. Entonces existe una matriz $E\in\mathbb{R}^{h\times c\,p^2}$ tal que
$$z_{:,a,b}=E\,\mathrm{vec}\big(X_{:,\,pa:pa+p,\;pb:pb+p}\big)+b,$$
que es exactamente la proyección lineal de parches aplanados del ViT. La diferencia es que acá el resultado queda como
tensor $h\times16\times16$ y no como secuencia.
""")

code(r"""
torch.manual_seed(0)
c, n, p, h = 3, 32, 2, 128
X = torch.randn(1, c, n, n)
conv = nn.Conv2d(c, h, kernel_size=p, stride=p)
z_conv = conv(X)                                                   # forma (1, h, n/p, n/p)

# lo mismo "a mano": cortar parches, aplanarlos y multiplicar por E (como en el ViT)
parches = X.unfold(2, p, p).unfold(3, p, p)                        # (1, c, n/p, n/p, p, p)
parches = parches.permute(0, 2, 3, 1, 4, 5).reshape(1, (n // p) ** 2, c * p * p)
E = conv.weight.reshape(h, c * p * p)                              # E[o, (q,u,v)] = w[o, q, u, v]
z_vit = (parches @ E.T + conv.bias).reshape(1, n // p, n // p, h).permute(0, 3, 1, 2)

print("forma de la salida:", tuple(z_conv.shape), "| fórmula de la Clase 6: (32 - 2)/2 + 1 =", (n - p) // p + 1)
print("máxima diferencia entre convolución y proyección lineal:", (z_conv - z_vit).abs().max().item())
""")

md(r"""
**Lectura.** La diferencia es cero (o del orden de $10^{-7}$, redondeo de `float32`): las dos operaciones son la misma.

### 3.2 Costo de la convolución separable

Una convolución estándar $h\to h$ con núcleo $k$ tiene $h^2k^2$ pesos. La separable (depthwise + pointwise) tiene
$hk^2+h^2$. El cociente es
$$\rho(k,h)=\frac{hk^2+h^2}{h^2k^2}=\frac{1}{h}+\frac{1}{k^2}.$$
Además, el número de multiplicaciones por imagen es $\mathrm{MAC}=m^2hcp^2+d\,m^2(hk^2+h^2)+h\,n_{cl}$ con $m=32/p$.
""")

code(r'''
def desglose(h, d, k, p, c=3, ncl=10):
    """Parámetros por componente (pesos + sesgo + 2 de BatchNorm por canal)."""
    return {"embebido": h * (c * p * p + 3), "depthwise": d * h * (k * k + 3),
            "pointwise": d * h * (h + 3), "clasificador": h * ncl + ncl}

def macs(h, d, k, p, c=3, ncl=10, n=32):
    m = n // p
    return m * m * h * c * p * p + d * m * m * (h * k * k + h * h) + h * ncl

for (h, d, k, p) in [(256, 8, 5, 2), (256, 8, 9, 2), (128, 8, 9, 2), (128, 8, 3, 2), (128, 8, 9, 4)]:
    D = desglose(h, d, k, p); tot = sum(D.values())
    print(f"ConvMixer-{h}/{d} k={k} p={p}: fórmula {tot:>7,} | PyTorch {contar_parametros(ConvMixer(h, d, k, p, 10)):>7,} | "
          f"pointwise {100 * D['pointwise'] / tot:4.1f} % | {macs(h, d, k, p) / 1e6:6.1f} M multiplicaciones por imagen")
print()
for k in (3, 5, 9):
    estandar = nn.Conv2d(256, 256, k, padding=k // 2, bias=False)
    separable = nn.Sequential(nn.Conv2d(256, 256, k, groups=256, padding=k // 2, bias=False), nn.Conv2d(256, 256, 1, bias=False))
    r = sum(q.numel() for q in separable.parameters()) / sum(q.numel() for q in estandar.parameters())
    print(f"k = {k}: separable / estándar = {r:.4f} | 1/h + 1/k² = {1 / 256 + 1 / k ** 2:.4f} | {1 / r:.0f} veces menos pesos")
''')

md(r"""
**Lectura.** La fórmula coincide con PyTorch y explica dos cosas que se ven después en los experimentos. Pasar de
$p=4$ a $p=2$ cuadruplica las multiplicaciones (de 14 a 55 millones) sin cambiar los parámetros, y por eso el modelo con
$p=4$ resultó casi cuatro veces más rápido. Y la convolución separable permite usar núcleos $9\times9$ pagando 62 veces
menos que una convolución estándar.

### 3.3 Campo receptivo

Con parche $p$ y $\ell$ bloques de núcleo $k$, una posición interna depende de una ventana de la imagen de lado
$$r_\ell=p\,[\,1+\ell\,(k-1)\,].$$
La idea de la demostración (informe, Sección 4.6) es que cada depthwise junta $k$ posiciones vecinas que, en la imagen,
están separadas por $p$ píxeles, así que agrega $(k-1)\,p$ píxeles al campo; la pointwise y la conexión residual no lo
agrandan. Acá lo mido de forma empírica: retropropago el gradiente de una posición central hasta la imagen y cuento
cuántos píxeles reciben gradiente distinto de cero.
""")

code(r"""
def campo_receptivo_medido(k, p, l, n=96, h=16):
    torch.manual_seed(0)
    m = ConvMixer(h, 8, k, p, 10).eval()            # sin entrenar; en eval BatchNorm usa estadísticas fijas
    sub = nn.Sequential(*list(m.children())[:3 + l])  # embebido (conv, GELU, BN) + l bloques
    X = torch.randn(1, 3, n, n, requires_grad=True)
    z = sub(X); centro = z.shape[-1] // 2
    z[0, :, centro, centro].sum().backward()
    filas = torch.nonzero(X.grad[0].abs().sum(0).sum(1) > 0).flatten()
    return int(filas.max() - filas.min() + 1)

print(" k  p  bloques | medido | p[1+ℓ(k-1)]")
for k, p in [(9, 2), (5, 2), (3, 2)]:
    for l in range(4):
        print(f"{k:2d} {p:2d} {l:6d}   | {campo_receptivo_medido(k, p, l):6d} | {p * (1 + l * (k - 1)):6d}")
""")

md(r"""
**Lectura.** Lo medido coincide exactamente con la fórmula. Con $k=9$ y $p=2$, en el segundo bloque el campo ya es de 34
píxeles, más que el lado de la imagen (32): cada posición puede usar información de toda la imagen, como hace la atención
global de un ViT. Con $k=3$ hacen falta ocho bloques. Ésa es la motivación de los núcleos grandes. Conviene recordar que
es el campo receptivo *teórico*: el efectivo es bastante menor y crece a medida que la red se entrena (Luo et al., 2016),
y eso va a importar al interpretar la ablación de $k$.

### 3.4 Gradiente de softmax con entropía cruzada

Con logits $s$, $\hat y=\mathrm{softmax}(s)$ y $L=-\sum_k y_k\log\hat y_k$, la derivada es
$$\frac{\partial L}{\partial s_i}=\hat y_i-y_i,$$
el mismo "error" que aparece en la regla del perceptrón (Clase 3). Lo compruebo con *autograd*, también con etiquetas
suaves como las que generan mixup y CutMix, y verifico que la pérdida es lineal en la etiqueta:
$L(s,\lambda y_i+(1-\lambda)y_j)=\lambda L(s,y_i)+(1-\lambda)L(s,y_j)$.
""")

code(r"""
torch.manual_seed(0)
s = torch.randn(5, 10, requires_grad=True)
y = torch.softmax(torch.randn(5, 10), 1)                     # etiquetas suaves (suman 1)
L = -(y * torch.log_softmax(s, 1)).sum(); L.backward()
print("máxima diferencia entre autograd y (ŷ - y):", (s.grad - (torch.softmax(s, 1) - y)).abs().max().item())

lam = 0.7
yi, yj = Fn.one_hot(torch.tensor([3]), 10).float(), Fn.one_hot(torch.tensor([5]), 10).float()   # gato, perro
ce = lambda yy: -(yy * torch.log_softmax(s[:1].detach(), 1)).sum()
print(f"pérdida con etiqueta mezclada: {ce(lam * yi + (1 - lam) * yj):.6f} | combinación de pérdidas: {lam * ce(yi) + (1 - lam) * ce(yj):.6f}")
""")

md(r"""
### 3.5 GELU, mixup y CutMix

$\mathrm{GELU}(x)=x\,\Phi(x)$, con $\Phi$ la distribución normal estándar, y su derivada es $\Phi(x)+x\,\varphi(x)$. A
diferencia de la sigmoide que vimos en la Clase 3, cuya derivada nunca supera $1/4$, la de GELU tiende a 1 para entradas
positivas, por lo que no achica el gradiente al apilar capas.

Mixup reemplaza un ejemplo por $\tilde x=\lambda x_i+(1-\lambda)x_j$ con etiqueta $\tilde y=\lambda y_i+(1-\lambda)y_j$;
CutMix pega un rectángulo de $x_j$ sobre $x_i$ y toma $\lambda$ igual a la fracción de área que queda de $x_i$.
""")

code(r"""
x = torch.linspace(-4, 4, 401, requires_grad=True)
g = Fn.gelu(x); g.sum().backward()
N = torch.distributions.Normal(0, 1)
print("máxima diferencia entre GELU' (autograd) y Φ + xφ:", (x.grad - (N.cdf(x) + x * N.log_prob(x).exp())).abs().max().item())
print(f"mínimo de GELU: {g.min().item():.3f} en x = {x[g.argmin()].item():.2f}")

# mixup y CutMix sobre un gato y un perro del entrenamiento
A, B = x_tr[np.flatnonzero(y_tr == 3)[7]] / 255, x_tr[np.flatnonzero(y_tr == 5)[3]] / 255
lam = 0.7
mezcla = lam * A + (1 - lam) * B
lado = int(round(32 * np.sqrt(1 - lam)))
recorte = A.copy(); recorte[4:4 + lado, 14:14 + lado] = B[4:4 + lado, 14:14 + lado]
fig, axs = plt.subplots(1, 4, figsize=(10, 2.8))
titulos = ["gato (y = gato)", "perro (y = perro)", f"mixup: {lam} gato + {1 - lam:.1f} perro", f"CutMix: λ = {1 - lado * lado / 1024:.2f}"]
for a, im, t in zip(axs, [A, B, mezcla, recorte], titulos):
    a.imshow(im); a.set_title(t, fontsize=9); a.axis("off")
plt.show()
""")

md(r"""
**Lectura.** Las cuatro verificaciones dan diferencias del orden del redondeo numérico. Con esto, las fórmulas que uso en
el informe para explicar los resultados (costo, campo receptivo, gradiente) quedan comprobadas sobre la misma
implementación que se entrenó.

## 4. Receta de entrenamiento

`src/entrenamiento.py` implementa la receta del repositorio oficial adaptada a CPU:

* **Pérdida:** entropía cruzada con salida softmax (etiquetas como índice de clase, equivalente a *one-hot*).
* **Optimizador:** AdamW (Loshchilov y Hutter, 2019). Sobre el descenso por gradiente de la Clase 4,
  $\theta_{t+1}=\theta_t-\eta\nabla L$, agrega momento ($m_t$), una escala por parámetro ($v_t$) y el decaimiento de pesos fuera del cociente:
  $$\theta_{t+1}=\theta_t-\eta_t\Big(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}+\lambda\,\theta_t\Big).$$
* **Tasa de aprendizaje triangular:** sube linealmente de 0 a $\eta_{\max}$ en el primer 40 % del entrenamiento, baja a
  $\eta_{\max}/20$ al 80 % y termina en 0.
* **Recorte de la norma del gradiente** en 1,0, *weight decay* $10^{-2}$ y lotes de 128.

**Diferencias con el artículo, por falta de cómputo:** 10 épocas en lugar de 200, $h=128$ en lugar de 256, y sin
RandAugment, mixup, CutMix ni *random erasing*. Con $p=1$ una sola época tardaba unas 3,5 horas en mi CPU, por eso uso $p=2$.
""")

code(r"""
cfg = dict(CFG["entrenamiento_cnn"]); print(json.dumps(cfg, indent=1))

# programa triangular de la tasa de aprendizaje (fracción del entrenamiento -> η/η_max)
puntos_t, puntos_eta = [0, 2 / 5, 4 / 5, 1], [0, 1, 1 / 20, 0]
t = np.linspace(0, 1, 201)
plt.figure(figsize=(4.8, 2.4))
plt.plot(t, np.interp(t, puntos_t, puntos_eta), color="#003366", lw=2)
plt.xlabel("fracción del entrenamiento"); plt.ylabel(r"$\eta/\eta_{max}$"); plt.title("Programa triangular"); plt.show()
""")

md(r"""
**Lectura.** El calentamiento inicial evita pasos grandes cuando BatchNorm y AdamW todavía no tienen buenas estimaciones;
el descenso final a cero achica el ruido de los mini-lotes y deja que el modelo se asiente en un mínimo. Es lo que en la
Clase 4 vimos al simular el descenso con distintos $\eta$: con una tasa grande el punto rebota alrededor del mínimo y con
una chica converge.

## 5. Experimentos

`src/experimentos.py` entrena cada modelo, lo evalúa una vez en el test y guarda en `results/<nombre>.json` la historia
por época, la exactitud, la matriz de confusión, los parámetros y la velocidad. En modo `"resultados"` esta celda sólo
lee esos archivos; así, el informe, el paper y este notebook usan los mismos números.
""")

code(r"""
if MODO == "rapido":
    E.correr_clasicos(rapido=True)
    for n in CFG["orden_cnn"]:
        E.correr_cnn(n, rapido=True)
elif MODO == "completo":
    E.correr_clasicos()
    for n in CFG["orden_cnn"]:
        E.correr_cnn(n)
sufijo = "_rapido" if MODO == "rapido" else ""
leer = lambda n: json.loads((RAIZ / "results" / f"{n}{sufijo}.json").read_text(encoding="utf8"))
cnn = {n: leer(n) for n in CFG["orden_cnn"]}
cla = leer("clasicos")
""")

md(r"""
## 6. Resultados de la escala reducida

### 6.1 Tabla comparativa

La exactitud es la proporción de aciertos en las 10 000 imágenes de prueba, $\hat a=\frac1n\sum_i\mathbf 1[\hat y_i=y_i]$.
""")

code(r"""
import pandas as pd
filas = []
for n, r in cnn.items():
    filas.append(["Clase 6", CFG["cnn"][n]["rol"], r["parametros"], 100 * r["acc_test"], r["throughput_img_s"], r["minutos"]])
filas += [["Clases 3-4", "MLP 3072-1024-512-10", cla["mlp"]["parametros"], 100 * cla["mlp"]["acc_test"], cla["mlp"]["throughput_img_s"], np.nan],
          ["ELM", f"ELM (L={cla['elm']['L_mejor']})", cla["elm"]["parametros"], 100 * cla["elm"]["acc_test"], np.nan, np.nan],
          ["ELM", "ML-ELM", np.nan, 100 * cla["ml_elm"]["acc_test"], np.nan, np.nan],
          ["Clases 2-3", f"Seudoinversa (λ={cla['lineal_seudoinversa']['lambda_cv']:g} por CV)", 30730, 100 * cla["lineal_seudoinversa"]["acc_test"], np.nan, np.nan],
          ["Clases 2-3", "Perceptrón simple (promediado)", 30730, 100 * cla["perceptron"]["acc_test"], np.nan, np.nan]]
tabla = pd.DataFrame(filas, columns=["en la cursada", "modelo", "parámetros", "test (%)", "img/s CPU", "min"]).sort_values("test (%)", ascending=False)
tabla.style.format({"parámetros": "{:,.0f}", "test (%)": "{:.2f}", "img/s CPU": "{:.0f}", "min": "{:.1f}"}, na_rep="—").hide(axis="index")
""")

md(r"""
**Lectura.** Conviene leer la tabla de abajo hacia arriba, que es el orden de la cursada. Los modelos lineales no pasan
de alrededor de 40 %, la ELM llega a 47 %, el MLP a 57 % y las CNN a 83-85 %. La columna de parámetros muestra que más
parámetros no implica más exactitud: el MLP tiene 16 veces más que el ConvMixer y queda 25 puntos abajo. Lo que cambia es
el sesgo inductivo. La convolución supone localidad y comparte pesos, la misma idea que en la Clase 6 llevó a la CNN a
pasar de 97 % a 99 % en MNIST frente a la red densa.

### 6.2 Curvas de aprendizaje de las CNN
""")

code(r"""
estilo = {"cm128_k9": ("#003366", "-"), "resnet": ("#D9822B", "--"), "cm128_k3": ("#5B9BD5", "-."), "cm128_p4": ("#8C8C8C", ":")}
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for n, r in cnn.items():
    c, ls = estilo[n]
    ep = [h["epoca"] for h in r["historia"]]
    axs[0].plot(ep, [h["perdida_entr"] for h in r["historia"]], color=c, ls=ls, lw=2, label=CFG["cnn"][n]["rol"])
    axs[1].plot(ep, [100 * h["acc_val"] for h in r["historia"]], color=c, ls=ls, lw=2, marker="o", ms=4)
axs[0].set(xlabel="época", ylabel="pérdida de entrenamiento"); axs[0].legend(fontsize=8, frameon=False)
axs[1].axhline(95.0, color="#C0392B", lw=1, ls="--"); axs[1].text(1, 95.6, "paper (256/8, 200 épocas): 95,0 %", color="#C0392B", fontsize=8)
axs[1].set(xlabel="época", ylabel="exactitud de validación (%)", ylim=(40, 100)); plt.show()
""")

md(r"""
**Lectura.** La pérdida de entrenamiento sigue bajando al final de las 10 épocas, así que todos los modelos seguirían
mejorando con más entrenamiento. La validación se aplana en las últimas épocas porque la tasa de aprendizaje llega a
cero, no porque el modelo haya terminado de aprender. La distancia a la línea roja es, en buena parte, el costo de
entrenar 20 veces menos con un modelo tres veces más chico.

### 6.3 Ablaciones frente a la Tabla 4 del artículo

Como la escala es distinta (128/8 y 10 épocas frente a 256/8 y 200), no espero los mismos valores absolutos. Lo que
comparo es la dirección y el tamaño relativo de cada efecto.
""")

code(r"""
paper = {"cm128_k9": 95.00, "cm128_k3": 94.08, "cm128_p4": 92.61}
base = 100 * cnn["cm128_k9"]["acc_test"]
for n, ref in paper.items():
    a = 100 * cnn[n]["acc_test"]
    print(f"{CFG['cnn'][n]['rol']:45s} réplica {a:6.2f} %  (Δ vs base {a - base:+5.2f})   paper {ref:6.2f} %  (Δ {ref - 95.00:+5.2f})")
r = cnn["resnet"]
print(f"\nResNet, misma receta: {100 * r['acc_test']:.2f} %  ({r['parametros']:,} parámetros)")
print(f"Velocidad de inferencia: ResNet {r['throughput_img_s']:.0f} img/s vs ConvMixer {cnn['cm128_k9']['throughput_img_s']:.0f} img/s "
      f"(×{r['throughput_img_s'] / cnn['cm128_k9']['throughput_img_s']:.1f})")
""")

md(r"""
**Lectura.** El efecto del parche se reproduce: con $p=4$ se pierden 4 puntos (en el artículo, 2,4). El del núcleo no:
con 10 épocas, $k=3$ rinde casi 2 puntos más que $k=9$, al revés que en el artículo. Mi interpretación, que desarrollo en
el informe, es que el modelo está en subajuste y el núcleo chico, con menos parámetros y un sesgo más local, converge
antes; el campo receptivo efectivo del núcleo grande necesita más entrenamiento para aprovecharse. También se reproduce
el costo: la ResNet es unas 3,7 veces más rápida que el ConvMixer con la misma exactitud, porque la depthwise de núcleo
grande está poco optimizada en las bibliotecas.

### 6.4 Matriz de confusión del modelo principal

La fila $r$ es la clase real y la columna $c$ la predicha; cada fila está normalizada a 100 %.
""")

code(r"""
M = np.array(cnn["cm128_k9"]["confusion"], float); M = 100 * M / M.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(6, 5)); ax.imshow(M, cmap="Blues", vmin=0, vmax=100)
for i in range(10):
    for j in range(10):
        if M[i, j] >= 3: ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 55 else "#333")
ax.set_xticks(range(10), CLASES, rotation=45, ha="right"); ax.set_yticks(range(10), CLASES)
ax.set(xlabel="predicha", ylabel="verdadera"); plt.show()
peores = sorted(((M[i, j], CLASES[i], CLASES[j]) for i in range(10) for j in range(10) if i != j), reverse=True)[:3]
print("Confusiones más frecuentes:", [f"{a}→{b} ({m:.0f} %)" for m, a, b in peores])
""")

md(r"""
**Lectura.** Los errores no se reparten al azar: se concentran en pares parecidos (gato y perro en ambos sentidos,
camión y auto) y varias clases de animales terminan como rana, lo que sugiere que el modelo usa mucho el color del
fondo. Es una buena señal (aprendió rasgos con sentido) y también un límite de la resolución de $32\times32$.

### 6.5 Filtros aprendidos por el embebido de parches

El embebido es la única capa que ve píxeles. Muestro los 64 primeros filtros $4\times4$ RGB del ConvMixer con $p=4$
(los de $p=2$ son demasiado chicos para verse).
""")

code(r"""
pt = RAIZ / "results" / "cm128_p4.pt"
if pt.exists():
    W = torch.load(pt, map_location="cpu")["0.weight"].numpy().transpose(0, 2, 3, 1)
    W = (W - W.min((1, 2, 3), keepdims=True)) / (np.ptp(W, axis=(1, 2, 3), keepdims=True) + 1e-8)
    fig, axs = plt.subplots(4, 16, figsize=(12, 3))
    for i, a in enumerate(axs.flat): a.imshow(W[i], interpolation="nearest"); a.axis("off")
    plt.show()
else:
    print("Pesos no disponibles (correr en modo completo).")
""")

md(r"""
**Lectura.** Aparecen bordes orientados y manchas de color, como en el Apéndice C del artículo y como las neuronas
simples de la corteza visual que se mencionaron en la Clase 6 (Hubel y Wiesel, 1962). Nadie programó estos detectores:
la red los aprendió. Hay además un vínculo con la Clase 1: Coates et al. (2011) obtuvieron filtros muy parecidos en
CIFAR-10 aplicando k-means a parches de imágenes, es decir, con aprendizaje no supervisado.

## 7. Modelos de la cursada sobre los mismos datos

### 7.1 Regresión lineal por seudoinversa con regularización (Clase 2) y perceptrón (Clase 3)

Con $X$ la matriz de píxeles y $T$ las etiquetas *one-hot*, minimizo $\|XW-T\|^2+\lambda\|W\|^2$. Igualando el gradiente
a cero y usando la descomposición en valores singulares $X=U\Sigma V^\top$:
$$W=(X^\top X+\lambda I)^{-1}X^\top T=V\,\mathrm{diag}\Big(\frac{\sigma_i}{\sigma_i^2+\lambda}\Big)U^\top T.$$
Con $\lambda=0$ es la seudoinversa; el factor $\sigma_i/(\sigma_i^2+\lambda)$ atenúa las direcciones de varianza chica.
Una sola SVD por pliegue alcanza para probar todos los $\lambda$ en la validación cruzada de 5 pliegues.
""")

code(r"""
r = cla["lineal_seudoinversa"]
for l, m, s in zip(r["lambdas"], r["cv_media"], r["cv_desvio"]):
    print(f"λ = {l:>8g}:  CV = {100 * m:5.2f} ± {100 * s:4.2f} %" + ("   ← elegido" if l == r["lambda_cv"] else ""))
print(f"Test (una sola vez): {100 * r['acc_test']:.2f} %")
print(f"Perceptrón simple multiclase (3 semillas): {100 * cla['perceptron']['acc_test']:.2f} %")
""")

md(r"""
**Lectura.** Sin regularización el sistema está mal condicionado (píxeles vecinos casi colineales) y la validación
empeora; la validación cruzada elige un $\lambda$ grande sin mirar el test. El perceptrón y la seudoinversa empatan cerca
de 40 %, porque comparten la misma limitación: una frontera lineal sobre píxeles. Es el problema del XOR de la Clase 3
llevado a imágenes. Como referencia, un clasificador al azar acertaría 10 %.

### 7.2 Máquina de aprendizaje extremo (ELM)

Los pesos de entrada son aleatorios y fijos, $H=g(XA+b)$, y sólo se resuelve la salida, $\beta=H^{+}T$, con la misma
fórmula regularizada de 7.1. No hay épocas ni gradiente.
""")

code(r"""
b = cla["elm"]["barrido"]
plt.figure(figsize=(5.5, 3.5))
plt.plot([q["L"] for q in b], [100 * q["acc_entr"] for q in b], "s--", color="#8C8C8C", label="entrenamiento")
plt.errorbar([q["L"] for q in b], [100 * q["acc_test"] for q in b], [100 * q["acc_test_desvio"] for q in b], fmt="o-", color="#003366", capsize=3, label="test")
plt.xlabel("neuronas ocultas L"); plt.ylabel("exactitud (%)"); plt.legend(frameon=False); plt.show()
print(f"ML-ELM (dos ELM-autoencoders + ELM): {100 * cla['ml_elm']['acc_test']:.2f} %")
""")

md(r"""
**Lectura.** Al aumentar $L$ mejoran el entrenamiento y la prueba, y la brecha entre ambos es chica: con 45 000
ejemplos y como mucho 3 000 neuronas el sistema está muy sobredeterminado y casi no hay sobreajuste. La ELM supera a los
modelos lineales porque agrega una no linealidad, pero sus rasgos son aleatorios y no aprovechan la relación entre
píxeles vecinos.

### 7.3 Una ELM se entrena en segundos

Esta celda siempre se ejecuta: entreno una ELM chica sobre 10 000 imágenes para mostrar la diferencia de costo.
""")

code(r"""
idx = np.random.default_rng(0).permutation(len(x_tr))[:10000]
Xa, Xt = normalizar(x_tr[idx]).reshape(10000, -1), normalizar(x_te).reshape(len(x_te), -1)
t0 = time.time(); elm = ELM(1500, "relu", 10.0, semilla=0).fit(Xa, y_tr[idx]); t = time.time() - t0
print(f"ELM L=1500 sobre 10 000 imágenes: {t:.1f} s de entrenamiento, test = {100 * (elm.predict(Xt) == y_te).mean():.2f} %")
""")

md(r"""
**Lectura.** La ELM se entrena en segundos con una SVD, mientras que el ConvMixer necesitó casi dos horas. El precio es la
exactitud.

## 8. Escala del artículo: Colab y Kaggle

Para separar un posible error de implementación de la falta de cómputo, corrí el mismo modelo en GPU T4 gratuitas con
ConvMixer-256/8, $k=5$, $p=2$ (594 186 parámetros), primero con la receta del repositorio oficial
(<https://github.com/locuslab/convmixer-cifar10>; Colab, 100 épocas, RandAugment, ColorJitter y *random erasing*) y
después con la del artículo (Kaggle, 200 épocas, mixup, CutMix y sin *weight decay*). El script es
`src/colab_receta_paper.py`. Una primera corrida de Colab se cortó en la época 84 al perderse la sesión (94,50 %); su
registro también está en `results/`.
""")

code(r"""
import re
f_json, f_log = RAIZ / "results" / "colab_gpu.json", RAIZ / "results" / "colab_gpu_corrida1_log.txt"
if f_json.exists():
    d = json.loads(f_json.read_text(encoding="utf8")); acc = [h["acc_test"] for h in d["historia"]]; nota = "100 épocas completas"
else:
    filas = re.findall(r"época\s+(\d+)/(\d+) \| entr ([\d.]+) \| test ([\d.]+)", f_log.read_text(encoding="utf8"))
    acc = [float(r[3]) for r in filas]; nota = f"corrida interrumpida en la época {len(acc)} de 100"
plt.figure(figsize=(6, 3.5)); plt.plot(range(1, len(acc) + 1), 100 * np.array(acc), color="#003366", label="Colab T4: receta del repositorio, 100 ép.")
print(f"Colab (T4, receta del repositorio): exactitud de test en la última época {100 * acc[-1]:.2f} % ({nota})")
# Kaggle: receta del artículo (200 épocas, mixup + CutMix, sin weight decay). results/kaggle_200ep.json
f_kg = RAIZ / "results" / "kaggle_200ep.json"
if f_kg.exists():
    k = json.loads(f_kg.read_text(encoding="utf8")); acc_k = [h["acc_test"] for h in k["historia"]]
    plt.plot(range(1, len(acc_k) + 1), 100 * np.array(acc_k), color="#D9822B", ls="--", label="Kaggle: receta del artículo, 200 ép.")
    seg_k = k["segundos_epoca_media"]
    print(f"Kaggle ({k['gpu']}, receta del artículo): exactitud en la última época {100 * acc_k[-1]:.2f} %; "
          f"{seg_k:.0f} s por época, {k['minutos']:.0f} min en total")
plt.axhline(95.21, color="#C0392B", ls="--", lw=1); plt.text(2, 95.8, "paper (k=5, p=2, 200 épocas): 95,21 %", color="#C0392B", fontsize=8)
plt.ylim(50, 100); plt.xlabel("época"); plt.ylabel("exactitud de test (%)"); plt.legend(loc="lower right", fontsize=8); plt.show()
""")

md(r"""
**Lectura.** Con la receta del repositorio la exactitud queda un punto abajo del valor publicado (94,47 %); con la del
artículo llega a **95,48 %** frente al 95,21 % publicado. Informo siempre la última época: elegir la mejor mirando el
test sería usar el test para decidir. Como cambiaron a la vez las épocas, mixup/CutMix y el *weight decay*, no puedo
atribuir la mejora a un solo factor; la Tabla 3 del artículo sugiere que lo que más pesa son las épocas.

## 9. Análisis estadístico

### 9.1 Intervalos de confianza y contrastes

La exactitud sobre $n=10\,000$ imágenes es una proporción binomial, con error estándar
$\mathrm{EE}=\sqrt{\hat a(1-\hat a)/n}$. Uso el intervalo de Wilson al 95 %:
$$\frac{\hat a+\frac{z^2}{2n}\pm z\sqrt{\frac{\hat a(1-\hat a)}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}},\qquad z=1{,}96,$$
y para comparar dos exactitudes, $z=(\hat a_1-\hat a_2)/\sqrt{\mathrm{EE}_1^2+\mathrm{EE}_2^2}$. Como las dos se miden
sobre el mismo test, lo ideal sería el contraste de McNemar con las predicciones pareadas; no tengo las del artículo, así
que uso esta aproximación, que es conservadora. Aclaración importante: esto sólo mide la variabilidad por el muestreo
del test, no la que viene de cambiar la semilla.
""")

code(r"""
from math import sqrt, erf

def wilson(a, n=10000, z=1.96):
    centro = (a + z * z / (2 * n)) / (1 + z * z / n)
    radio = z * sqrt(a * (1 - a) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centro - radio, centro + radio

def contraste(a1, a2, n=10000):
    ee = sqrt(a1 * (1 - a1) / n + a2 * (1 - a2) / n); z = (a1 - a2) / ee
    p = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
    return ee, z, p

kaggle = json.loads((RAIZ / "results" / "kaggle_200ep.json").read_text(encoding="utf8"))["acc_test_final"]
acc = {"Kaggle, receta del artículo": kaggle, "Artículo (k=5)": 0.9521,
       "ConvMixer-128/8 k=9": cnn["cm128_k9"]["acc_test"], "ResNet": cnn["resnet"]["acc_test"],
       "ConvMixer-128/8 k=3": cnn["cm128_k3"]["acc_test"], "ConvMixer-128/8 p=4": cnn["cm128_p4"]["acc_test"]}
for nombre, a in acc.items():
    lo, hi = wilson(a); print(f"{nombre:28s} {100 * a:6.2f} %   IC 95 % = [{100 * lo:5.2f}; {100 * hi:5.2f}]")
print()
for a1, a2 in [("Kaggle, receta del artículo", "Artículo (k=5)"), ("ResNet", "ConvMixer-128/8 k=9"),
               ("ConvMixer-128/8 k=3", "ConvMixer-128/8 k=9"), ("ConvMixer-128/8 k=9", "ConvMixer-128/8 p=4")]:
    ee, z, p = contraste(acc[a1], acc[a2])
    print(f"{a1} − {a2}: {100 * (acc[a1] - acc[a2]):+5.2f} puntos | EE {100 * ee:.2f} | z = {z:5.2f} | p = {p:.3g}")
""")

md(r"""
**Lectura.** La réplica y el artículo no difieren de forma significativa ($p\approx0{,}36$): lo correcto es decir que la
réplica *iguala* el valor publicado, no que lo supera. ConvMixer y ResNet también empatan. Las dos ablaciones sí superan
el ruido del test; la del núcleo va en sentido contrario al artículo, y una sola semilla no me permite descartar que
parte de esos 2 puntos sea variabilidad de entrenamiento.

### 9.2 Métricas por clase (Clase 5)

A partir de la matriz de confusión $M$ (filas: clase real; columnas: predicha):
$$P_c=\frac{M_{cc}}{\sum_r M_{rc}},\qquad R_c=\frac{M_{cc}}{\sum_j M_{cj}},\qquad F1_c=\frac{2P_cR_c}{P_c+R_c},\qquad \text{macro-}F1=\frac{1}{10}\sum_c F1_c.$$
""")

code(r"""
M = np.array(cnn["cm128_k9"]["confusion"], float)
P = np.diag(M) / M.sum(0)          # precisión: de lo que predije como c, cuánto era c
R = np.diag(M) / M.sum(1)          # sensibilidad: de lo que era c, cuánto detecté
F1 = 2 * P * R / (P + R)
print(pd.DataFrame({"precisión": P, "sensibilidad": R, "F1": F1}, index=CLASES).round(3).to_string())
print(f"\nexactitud = {np.trace(M) / M.sum():.4f} | macro-F1 = {F1.mean():.4f}")
""")

md(r"""
**Lectura.** Con clases balanceadas la macro-F1 (82,5 %) casi coincide con la exactitud (82,7 %), por eso la exactitud
alcanza como métrica global. Por clase aparecen diferencias que la exactitud oculta: gato es la más difícil (F1 0,67) y
rana tiene sensibilidad alta pero la peor precisión, porque funciona como clase "refugio". En un problema clínico
desbalanceado, como detectar una lesión vertebral inestable, esta asimetría sería central y la exactitud global no
alcanzaría.

## 10. Conclusiones de la réplica

1. **La implementación es correcta.** El conteo de parámetros coincide con la ec. 4 del artículo, las derivaciones del
   informe se verifican numéricamente (Sección 3) y con la receta del artículo la exactitud llega a 95,48 %, que iguala
   el 95,21 % publicado (diferencia no significativa, Sección 9).
2. **Con poco cómputo, ConvMixer y ResNet empatan** (82,7 % y 83,0 %), pero la ResNet es unas 3,7 veces más rápida. El
   costo del ConvMixer se reproduce; su ventaja en exactitud, a esta escala, no.
3. **Ablaciones.** El efecto del parche se reproduce ($p=4$ pierde 4 puntos). El del núcleo grande no: con 10 épocas
   $k=3$ rinde 2 puntos más, lo que atribuyo a que el campo receptivo efectivo necesita entrenamiento para crecer.
4. **Sesgo inductivo.** Lineales (≈ 40 %) < ELM (47 %) < MLP (57 %) ≪ CNN (83-85 %). Los supuestos correctos sobre los
   datos (localidad, pesos compartidos) valen más que la cantidad de parámetros.
5. **Limitaciones.** Una semilla por CNN, 10 épocas y un modelo más chico en la escala reducida; en GPU se cambiaron tres
   factores a la vez. Las diferencias menores a medio punto no deben interpretarse.

## Referencias

- Coates, A., Ng, A. y Lee, H. (2011). An analysis of single-layer networks in unsupervised feature learning. En *Proceedings of the Fourteenth International Conference on Artificial Intelligence and Statistics* (pp. 215–223). PMLR.
- He, K., Zhang, X., Ren, S. y Sun, J. (2016). Deep residual learning for image recognition. En *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 770–778). https://doi.org/10.1109/CVPR.2016.90
- Huang, G.-B., Zhu, Q.-Y. y Siew, C.-K. (2006). Extreme learning machine: Theory and applications. *Neurocomputing, 70*(1–3), 489–501. https://doi.org/10.1016/j.neucom.2005.12.126
- Hubel, D. H. y Wiesel, T. N. (1962). Receptive fields, binocular interaction and functional architecture in the cat's visual cortex. *The Journal of Physiology, 160*(1), 106–154. https://doi.org/10.1113/jphysiol.1962.sp006837
- Krizhevsky, A. (2009). *Learning multiple layers of features from tiny images* [Informe técnico]. University of Toronto.
- Loshchilov, I. y Hutter, F. (2019). Decoupled weight decay regularization. En *International Conference on Learning Representations*. https://doi.org/10.48550/arXiv.1711.05101
- Luo, W., Li, Y., Urtasun, R. y Zemel, R. (2016). Understanding the effective receptive field in deep convolutional neural networks. *Advances in Neural Information Processing Systems, 29*, 4898–4906.
- Trockman, A. y Kolter, J. Z. (2023). Patches are all you need? *Transactions on Machine Learning Research*. https://doi.org/10.48550/arXiv.2201.09792
""")

nb = nbformat.v4.new_notebook(cells=C)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
nb.metadata["colab"] = {"provenance": []}
nbformat.write(nb, RAIZ / "notebooks" / "replica_convmixer.ipynb")
print("celdas:", len(C))
