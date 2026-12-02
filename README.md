# Servidor distribuido de pipelines de entrenamiento

Proyecto final de Sistemas Distribuidos. El sistema recibe pedidos para entrenar 3 modelos (regresion lineal, MLP y CNN) con nuScenes mini, los parte en trabajos y los reparte entre varios nodos que corren en paralelo. Todo corre en Docker y se comunica por gRPC.

**Integrantes:**

- Bruno Sebastián Esguerra Corona
- Karol Joseph Gutiérrez Velázquez
- Juan Manuel Hernández Soto
- Alan Abi Rico Medina
- Luis Diego Hernández López

## Que hay en el repo

| Carpeta | Que tiene |
|---|---|
| `comunicacion/` | `entrenamiento.proto`, el contrato gRPC |
| `servidor_cliente/` | el coordinador (`servidor.py`, `gestor_trabajos.py`), el planificador del grid y el cliente |
| `trabajadores/` | el nodo (`trabajador.py`), el ejecutor del pipeline, checkpoints e historial |
| `modelos/` | los 3 pipelines: `regresion_lineal.py`, `mlp.py`, `cnn.py` |
| `dashboard/` | el dashboard en tiempo real |
| `datos/` | `preparar_nuscenes.py` y las carpetas de datos |
| `resultados/` | scripts para mandar trabajos, la medicion y los reportes |

## Como funciona

```mermaid
flowchart LR
    C[Cliente] -- gRPC --> S
    subgraph S[Coordinador]
        G[Gestor de trabajos<br/>cola + job_id + token]
        V[Vigilante<br/>heartbeat y plazos]
        E[(estado_coordinador.json)]
    end
    T1[Trabajador 1] -- pide trabajo / heartbeat / resultado --> S
    T2[Trabajador 2] --> S
    TN[Trabajador N] --> S
    S -- stream de fotos --> D[Dashboard :8081]
    T1 --- R[(runs/ y checkpoints)]
```

1. El cliente manda un trabajo o un grid search.
2. El coordinador saca el `job_id` con un hash (modelo + configuracion + version de datos + semilla) y lo mete a la cola. Si ya existia no lo vuelve a crear.
3. Los trabajadores mandan heartbeat cada 5 seg y cuando estan libres piden trabajo. A cada asignacion se le da un token nuevo.
4. El trabajador entrena, guarda checkpoints y el resultado en `runs/<job_id>/` y lo reporta. El coordinador solo acepta el resultado si el token sigue siendo el vigente.
5. El vigilante revisa cada 5 seg. Si un nodo deja de mandar heartbeat o un trabajo se pasa del plazo de su modelo, el trabajo regresa a la cola.

## Patrones que usamos

| Patron | Para que lo usamos | Donde esta |
|---|---|---|
| Coordinador con cola de trabajos | recibe los pedidos, arma los trabajos del grid, guarda el estado de cada uno y los reasigna | `servidor_cliente/gestor_trabajos.py`, `servidor.py` |
| Health check y heartbeat | cada nodo avisa cada 5 seg; si pasan 30 seg sin aviso se da por caido y sus trabajos regresan a la cola. En docker el healthcheck dice si el nodo ya esta listo | `trabajador.py`, `vigilar_nodos` en `servidor.py`, `docker-compose.yml` |
| Timeout | 15 seg por llamada gRPC y un plazo por trabajo segun el modelo (lineal 5 min, MLP 20 min, CNN 1 hora). Si se vence, se reasigna | `TIMEOUT_GRPC` en `trabajador.py`, `PLAZOS_MODELO` en `servidor.py` |
| Retry con backoff y jitter | si una llamada falla por algo pasajero se reintenta esperando 1, 2, 4, 8 seg mas un poco al azar, maximo 5 intentos. Es seguro porque los trabajos son idempotentes | `llamar_con_reintento` en `trabajador.py` |
| Idempotencia | `job_id` determinista, un envio repetido regresa el que ya existe, un solo resultado por job_id (token), escritura atomica y semillas fijas | `gestor_trabajos.py`, `historial.py`, `checkpoints.py` |
| Consumidores competidores | los nodos piden trabajo cuando estan libres, asi los rapidos toman mas y el reparto se equilibra solo | `SolicitarTrabajo` |

Si se cae el coordinador: la cola y el estado de los trabajos se guardan en `resultados/estado_coordinador.json` cada vez que algo cambia. Al volver a levantarlo se lee ese archivo, lo pendiente regresa a la cola y a los nodos se les da unos segundos para volver a mandar heartbeat antes de reasignar lo que estaban corriendo.

## Como levantarlo desde cero

Se necesita Docker Desktop y Python 3 en la compu.

### 1. Preparar los datos (una sola vez)

1. Bajar nuScenes **v1.0-mini** de la carpeta del profe y descomprimirla en `datos/nuscenes/` (adentro deben quedar `v1.0-mini/`, `samples/`, `sweeps/` y `maps/`).
2. Instalar lo necesario y correr el script:

```bash
python -m venv venv
venv\Scripts\activate          # en linux/mac: source venv/bin/activate
pip install nuscenes-devkit==1.2.0 Pillow==12.3.0 numpy==1.26.4
python datos/preparar_nuscenes.py
```

Esto crea `datos/procesados/objetos.csv` (para lineal y MLP, se predice el numero de puntos de lidar) y `datos/procesados/recortes.npy` (recortes de 64x64 para la CNN con vehiculo, peaton y otros). Train, validacion y prueba se separan por escena.

### 2. Construir y levantar

```bash
docker compose build
docker compose up -d --scale trabajador=4 servidor trabajador dashboard
docker compose ps        # servidor y trabajadores deben salir "healthy"
```

Dashboard: http://localhost:8081

### 3. Mandar trabajos

```bash
# menu del cliente (un trabajo, grid search, consultar)
docker compose run --rm cliente

# los 34 trabajos de referencia y esperar a que terminen
docker compose run --rm cliente python3 resultados/enviar_trabajos.py referencia v1 42
```

### 4. Apagar

```bash
docker compose down
```

## Medicion de tiempo

```bash
python resultados/medir.py                      # base + 1, 2 y 4 nodos, 3 veces cada uno
python resultados/medir.py --solo-reporte       # solo rehacer el reporte
```

Corre los 34 trabajos sin el sistema (T_base) y luego con 1, 2 y 4 nodos contando el arranque de los contenedores. Antes de cada corrida borra `runs/` y los checkpoints para que nada salga de lo guardado. Si se corta, se vuelve a correr y sigue donde iba. El reporte queda en `resultados/medicion/reporte_medicion.md` con promedio, desviacion, % de reduccion y la comparacion de metricas contra la base.

## Bitacora de experimentos

```bash
docker compose up -d --scale trabajador=4 servidor trabajador dashboard
docker compose run --rm -v ./runs:/workspace/runs -v ./datos/procesados:/workspace/datos/procesados:ro cliente python3 resultados/bitacora.py v1 42
```

Manda por el sistema el conjunto de referencia (34 trabajos) y los 3 experimentos propios, espera a que terminen y escribe `resultados/BITACORA.md` con ID y job_id, hipotesis, modelo y datos, configuracion, resultados (validacion, prueba, tiempo y nodo) y conclusion. Los experimentos son:

- **E1:** regresion lineal con variables basicas contra geometricas
- **E2:** MLP con y sin normalizar las variables
- **E3:** CNN con y sin aumento de datos y normalizacion de imagenes

Si un trabajo ya existia no se vuelve a entrenar, solo se consulta. Correrlo despues de la medicion, porque `medir.py` borra `runs/` entre corridas.

## Pruebas para la demo

| Prueba | Comando | Que debe pasar |
|---|---|---|
| Modelo no soportado | en el cliente mandar un tipo que no existe | sale `INVALID_ARGUMENT` |
| Matar un nodo a media CNN | `docker kill <trabajador>` | a los ~30 seg el trabajo sale reasignado en el dashboard y otro nodo lo sigue desde su checkpoint |
| Nodo lento | `docker update --cpus 0.05 <trabajador>` | si se pasa del plazo de su modelo se reasigna (para la demo se puede bajar `PLAZO_CNN` en el compose) |
| Envio repetido | mandar 2 veces el mismo trabajo | la segunda dice que ya existia, queda un solo resultado |
| Resultado de un nodo reemplazado | `docker pause <trabajador>`, esperar a que se reasigne, `docker unpause` | su resultado se rechaza por el token |
| Se cae el coordinador | `docker kill servidor` y luego `docker start servidor` | los trabajos siguen donde iban |
| Health check y limites | `docker compose ps` y `docker stats` | salen `healthy` y con su limite de CPU y memoria |
| Se cae el dashboard | `docker stop dashboard` | el sistema sigue entrenando igual |
