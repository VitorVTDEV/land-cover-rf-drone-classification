# Land Cover Classification & Spatial Processing of Drone RGB Orthomosaics

Pipeline geoespacial e de Machine Learning em Python para pre-processamento raster/vetorial, extracao de indices espectrais RGB, classificacao supervisionada Random Forest em blocos, pos-processamento espacial e validacao estatistica.

## Estrutura
- src/01_create_masks.py: geracao de mascaras vetoriais de recorte
- src/02_clip_rasters.py: deteccao de fundo NoData e aplicacao de mascara de transparencia GDAL
- src/03_resample_resolution.py: padronizacao de resolucao espacial (GSD em cm)
- src/04_spectral_indices.py: indices de vegetacao e solo no espectro visivel (RGB)
- src/05_rf_block_classification.py: classificacao Random Forest em blocos com validacao cruzada estratificada
- src/06_confusion_matrix_validation.py: matriz de confusao, acuracia global, produtor/usuario, F1 e indice Kappa
- src/07_spatial_filtering.py: suavizacao pos-classificacao com filtro de mediana
- src/08_beta_diversity_analysis.py: analise de diversidade beta (dissimilaridade de Sorensen) e geracao de heatmap
- src/utils/spatial_tools.py: conversao vetor-raster, poligonizacao e generalizacao de poligonos

## Execucao
pip install -r requirements.txt
Posicione os rasters (.tif), shapefiles (.shp) e tabelas (.csv) em data/input/ e execute os scripts de src/ em ordem numerica.
