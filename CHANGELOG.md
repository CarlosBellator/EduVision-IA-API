# Changelog

Todas as mudanças relevantes da EduVision-IA API. Versões no formato [SemVer](https://semver.org/lang/pt-BR/).

## [1.2.0] — 2026-12-13

### Leitura
- O trecho da linha que passa por cima do eixo X (móvel parado, v = 0 ou x = 0) passa a ser lido. Antes ele era apagado junto com o eixo. O trecho é achado onde o eixo fica mais grosso ou muda de cor, comparado com o eixo Y.

### Testes
- Na avaliação sintética, a linha passa a ser desenhada por cima dos eixos, como numa figura impressa.

## [1.1.0] — 2026-12-13

### Segurança
- A resolução da imagem é lida no cabeçalho do arquivo antes de decodificá-la. Imagens pequenas que declaram uma resolução enorme ("bombas de descompressão") são recusadas com 413 sem ocupar memória: um PNG de 40 KB com 144 milhões de pixels levava o processo a 919 MB; agora é recusado logo.

### Leitura dos gráficos
- **Fotos tortas:** a inclinação é medida pelas linhas dos eixos (as horizontais e as verticais precisam concordar) e a imagem é endireitada até 12°, com um aviso. Antes, com 2° de inclinação a leitura já falhava; nos testes com 4 gráficos, de -12° a 12°, passou de 2 em 48 para 48 em 48.
- **Mais de uma linha** no mesmo gráfico: a API avisa que só uma foi lida.
- **Escala logarítmica** (1, 10, 100…): a API avisa que a leitura supõe escala linear.
- **Curvas** (MUV, parábolas): trechos curvos ganham pontos intermediários, arredondados a 1/20 da marcação. As retas continuam com um ponto por canto.
- **Rótulos:** número de marcação grudado no rótulo ("4 t (s)") é removido.

### Outros
- `pillow` passa a ser dependência; os testes usam `httpx2`, que o `starlette` pede no lugar do `httpx`.
- Testes novos em `tests/test_correcoes.py`.

## [1.0.0] — 2026-12-05

Primeira versão no Space do Hugging Face: detecção com YOLOv8 (ONNX) e leitura com OpenCV e OCR, sem IA generativa.
