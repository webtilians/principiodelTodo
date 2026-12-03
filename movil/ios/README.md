# INFINITO para iPhone

La app de iPhone de INFINITO, fase M1 del
[dossier del recolector](../../docs/INFINITO_IPHONE_RECOLECTOR_DOSSIER_2026-12-02.md). Es Swift y SwiftUI, sin
dependencias, para iOS 17 o posterior. Es un dispositivo de la INFINITO Device API v1
([remote_device_api.py](../../src/infinito3/remote_device_api.py)): solo añade a la memoria y nunca la lee.

## Qué hace

- **Entrar**: OAuth con PKCE en una sesión privada del navegador del sistema. La app se registra como
  «INFINITO para iPhone» y pide el ámbito `infinito:device` y tres capacidades: `phone.motion`, `note` y
  `phone.notifications`. Los tokens viven en el Llavero. Se refresca un token cada vez, porque el refresco rota.
- **Movimiento** (`phone.motion`): solo si lo enciendes y con la app abierta. Usa el mismo recuento de sacudidas que
  la página Dispositivos, y manda un evento por episodio cuando el iPhone se queda quieto.
- **«Anotar en INFINITO»** (`note`): una acción de Siri y Atajos («Oye Siri, anota en INFINITO»). Para compartir
  desde otra app, un atajo con «Mostrar en la hoja de compartir» que llame a esta acción.
- **«Mandar notificación a INFINITO»** (`phone.notifications`): para la automatización de iOS 27 «Al recibir una
  notificación de…». Firma con la sesión de la app, así que el atajo no lleva ninguna clave. El servidor agrupa por
  conversación; esa parte llega con el PR #245.
- **Sin red**: los eventos esperan en un archivo de la app, protegido hasta el primer desbloqueo, y se reenvían con
  el mismo `event_id`, así que no se duplican. Se descartan los que tienen más de 7 días, porque el servidor ya no
  los acepta.

## Cómo se compila

No hay Mac: lo hace GitHub Actions ([ios-movil.yml](../../.github/workflows/ios-movil.yml)).

- En cada push a `movil/**`, genera el proyecto con XcodeGen a partir de [project.yml](project.yml), pasa las pruebas
  en un simulador y compila sin firmar.
- A mano (Actions → «iPhone (INFINITO)» → Run workflow), firma y sube a TestFlight. Para eso hacen falta:
  - la ficha de la app en App Store Connect, con el bundle id `com.infinitomemory.app`;
  - en este repositorio, los secretos de DH Trails: `ASC_KEY_ID`, `ASC_ISSUER_ID`, `ASC_KEY_P8`, `APPLE_TEAM_ID` y
    `CERTIFICATE_PRIVATE_KEY`.

Con un Mac: `brew install xcodegen`, luego `cd movil/ios` y `xcodegen generate`, y se abre `INFINITO.xcodeproj`.
