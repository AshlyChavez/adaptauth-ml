# Datos

Los datasets no se versionan en el repositorio. Para reproducir los experimentos se descargan y se colocan en esta carpeta.

## SuspiciousLogin

- **Fuente:** https://github.com/salomaopena/SuspiciousLoginDataset
- **Archivo:** `suspicious_logins_public_v1.csv`, que se coloca en `data/`.
- **Versión:** commit `68cf94b` del repositorio fuente (27-09-2026). El 22-10-2026 el autor publicó la versión 2 (`suspicious_logins_public_v2.csv`, 73 526 eventos y otras columnas), que no es la usada en la tesis. Para obtener la versión 1: `git clone https://github.com/salomaopena/SuspiciousLoginDataset.git && git -C SuspiciousLoginDataset checkout 68cf94b`.
- **Contenido:** 73 528 inicios de sesión exitosos en Google Workspace de dos instituciones, en un periodo de ocho meses.
- **Etiqueta:** `is_suspicious`.
- **Licencia:** CC BY-NC 4.0.

## CERT Insider Threat Test Dataset r4.2

- **Fuente:** Lindauer, B. (2020). *Insider Threat Test Dataset*. Carnegie Mellon University. https://doi.org/10.1184/R1/12841247.v1
- **Archivos necesarios:**
  - `logon.csv`;
  - la carpeta `LDAP/`;
  - la carpeta `answers/` (respuestas oficiales de r4.2).
- **Ubicación:** se colocan en `data/CERT_r4.2/`.
- **Licencia:** CC BY 4.0.

## ATO risk scoring (replicación externa)

- **Fuente:** Addin (2026). *Account takeover detection & login risk scoring*. https://github.com/Addin2nd/ato-risk-scoring
- **Archivo necesario:** `data/login_events.csv.gz` del repositorio fuente (commit `19ff27a`).
- **Contenido:** 332 869 intentos de inicio de sesión sintéticos de 2 500 usuarios (mayo a agosto), con tomas de cuenta inyectadas.
- **Uso:** `python run_validacion_externa.py --data ruta/login_events.csv.gz`.
- **Licencia:** MIT.

## Google Colab

Los cuadernos esperan los datos en `MyDrive/AdaptAuth-ML/`. Si el archivo ya está en Drive, no se vuelve a descargar.
