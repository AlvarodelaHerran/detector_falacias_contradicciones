# Detector de falacias y contradicciones — proyecto NLP

## Git
- NUNCA hagas commits ni push. Los commits los hace siempre el usuario.
- Si alguna vez se redacta un mensaje de commit o PR, sin líneas `Co-Authored-By` ni "Generated with Codex".
- No crees ramas con nombres tipo `Codex/...`.
- Los ficheros de herramientas (AGENTS.md, .Codex/, BITACORA.md, etc.) están en `.git/info/exclude`. No los muevas a `.gitignore` ni toques `.gitignore` para eso.

## Al empezar una sesión
- Lee `BITACORA.md` (decisiones tomadas y su porqué), `TAREAS.md` (qué está hecho y qué falta) y `ESQUEMA_DATOS.md` (formato de los datos) antes de proponer nada.
- Entrega actual (E3): lee también `ARQUITECTURA_E3.md` (diseño de datos, modelos, experimentos y evaluación) y `TAREAS_E3.md` (tareas de la E3).
- El profesor permite usar agentes; lo que no se quiere es que el historial muestre qué cambios son de IA.

## Forma de trabajar
- El usuario dirige: él dice qué hacer y yo lo escribo. No hay roadmap que yo ejecute de forma autónoma.
- Primero se discute el plan general; luego se concretan los pasos uno a uno. No avances al siguiente paso sin que el usuario lo pida.
- Ante una decisión de diseño, propón y pregunta antes de implementar.

## Código
- Todo el código va en notebooks `.ipynb` (proyecto académico). Si algo encaja mejor en otro tipo de fichero, proponerlo antes.
- No escribas nada en el `README.md`: lo redacta el grupo.
- Prioridad número uno: que sea fácil de entender.
- Nombres claros, funciones cortas, sin abstracciones innecesarias ni trucos "inteligentes".
- Comentarios donde aporten (el porqué), no en cada línea.

## Bitácora
- Mantén `BITACORA.md` actualizado al terminar cada paso: qué se ha hecho, problemas que han surgido y cómo se han resuelto.
- Entradas con fecha, breves y concretas.
