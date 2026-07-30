import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="DataCo - Analítica de Supply Chain", layout="wide")

@st.cache_resource
def cargar_artefactos():
    return {
        'modelo_rf': joblib.load('src/models/rf_rentabilidad.pkl'),
        'kmeans': joblib.load('src/models/kmeans_segmentacion.pkl'),
        'scaler_rfm': joblib.load('src/models/scaler_rfm.pkl'),
        'onehot_encoder': joblib.load('src/models/onehot_encoder.pkl'),
        'encoding_categoria': joblib.load('src/models/encoding_categoria.pkl'),
        'encoding_iso3': joblib.load('src/models/encoding_iso3.pkl'),
        'media_global': joblib.load('src/models/media_global_benefit.pkl'),
        'imputer_gdp': joblib.load('src/models/imputer_gdp.pkl'),
        'imputer_inf': joblib.load('src/models/imputer_inf.pkl'),
        'categorias_validas': joblib.load('src/models/categorias_validas.pkl'),
        'columnas_modelo': joblib.load('src/models/columnas_modelo.pkl'),
        'mapa_clusters_segmento': joblib.load('src/models/mapa_clusters_segmento.pkl'),
        'mapa_paises': pd.read_csv('src/models/mapa_paises.csv'),
        'world_bank': pd.read_csv('src/models/world_bank.csv'),
    }

art = cargar_artefactos()

st.title("🚚 DataCo — Analítica de Supply Chain")
st.caption("Proyecto final de ciencia de datos — 4Geeks Academy")

tab1, tab2 = st.tabs(["📈 Predicción de rentabilidad", "👥 Segmentación de cliente"])

with tab1:
    st.header("Predicción de rentabilidad de un pedido")
    st.write("Completa los datos del pedido para estimar el beneficio esperado (USD).")

    col1, col2, col3 = st.columns(3)
    with col1:
        categoria = st.selectbox("Categoría de producto", art['categorias_validas']['Category_Name'])
        precio = st.number_input("Precio del producto (USD)", min_value=1.0, value=100.0, step=1.0)
        cantidad = st.number_input("Cantidad", min_value=1, max_value=5, value=1)
        descuento_rate = st.slider("Tasa de descuento", 0.0, 0.25, 0.10, step=0.01)
    with col2:
        pais = st.selectbox("País de destino", sorted(art['mapa_paises']['Order_Country'].dropna().unique()))
        mercado = st.selectbox("Mercado", art['categorias_validas']['Market'])
        region = st.selectbox("Región del pedido", art['categorias_validas']['Order_Region'])
        anio = st.selectbox("Año del pedido", [2015, 2016, 2017, 2018])
    with col3:
        envio_modo = st.selectbox("Modo de envío", art['categorias_validas']['Shipping_Mode'])
        estado_entrega = st.selectbox("Estado de entrega", art['categorias_validas']['Delivery_Status'])
        segmento_cliente = st.selectbox("Segmento de cliente", art['categorias_validas']['Customer_Segment'])
        tipo_pago = st.selectbox("Tipo de pago", art['categorias_validas']['Type'])

    dias_programados = st.slider("Días de envío programados", 0, 6, 3)
    dias_reales = st.slider("Días de envío reales", 0, 6, 3)
    riesgo_tardio = 1 if dias_reales > dias_programados else 0

    if st.button("Predecir rentabilidad", type="primary"):
        descuento_monto = precio * cantidad * descuento_rate

        fila_pais = art['mapa_paises'][art['mapa_paises']['Order_Country'] == pais]
        iso3 = fila_pais['iso3'].values[0] if len(fila_pais) else None

        wb_fila = art['world_bank'][(art['world_bank']['iso3'] == iso3) & (art['world_bank']['year'] == min(anio, 2017))]
        if len(wb_fila):
            gdp = wb_fila['gdp_per_capita'].values[0]
            inf = wb_fila['inflation_pct'].values[0]
        else:
            gdp, inf = np.nan, np.nan
        gdp = art['imputer_gdp'].transform([[gdp]])[0][0] if pd.isna(gdp) else gdp
        inf = art['imputer_inf'].transform([[inf]])[0][0] if pd.isna(inf) else inf

        cat_enc = art['encoding_categoria'].get(categoria, art['media_global'])
        iso3_enc = art['encoding_iso3'].get(iso3, art['media_global'])

        entrada_ohe = pd.DataFrame([{
            'Market': mercado, 'Shipping_Mode': envio_modo, 'Delivery_Status': estado_entrega,
            'Customer_Segment': segmento_cliente, 'Type': tipo_pago, 'Order_Region': region
        }])
        ohe_valores = art['onehot_encoder'].transform(entrada_ohe)
        ohe_cols = art['onehot_encoder'].get_feature_names_out(entrada_ohe.columns)
        ohe_df = pd.DataFrame(ohe_valores, columns=ohe_cols)

        base = pd.DataFrame([{
            'Days_for_shipment_scheduled': dias_programados,
            'Days_for_shipping_real': dias_reales,
            'Late_delivery_risk': riesgo_tardio,
            'Latitude': 25.0, 'Longitude': -80.0,
            'Order_Item_Discount': descuento_monto,
            'Order_Item_Discount_Rate': descuento_rate,
            'Order_Item_Product_Price': precio,
            'Order_Item_Quantity': cantidad,
            'order_year': anio,
            'gdp_per_capita': gdp,
            'inflation_pct': inf,
            'Category_Name_enc': cat_enc,
            'iso3_enc': iso3_enc,
        }])

        entrada_final = pd.concat([base, ohe_df], axis=1)
        entrada_final = entrada_final.reindex(columns=art['columnas_modelo'], fill_value=0)

        prediccion = art['modelo_rf'].predict(entrada_final)[0]

        st.metric("Beneficio estimado", f"${prediccion:,.2f}")
        if prediccion < 0:
            st.warning("⚠️ Este pedido tiene beneficio negativo esperado (pérdida).")
        else:
            st.success("✅ Pedido con beneficio positivo esperado.")
        st.caption("Nota: el modelo tiene R²≈0.02 en test — úsalo como referencia orientativa, no como predicción exacta. La rentabilidad por pedido individual tiene alta variabilidad no capturada por estas variables (ver metodología en el notebook).")

with tab2:
    st.header("Clasificación de segmento de cliente")
    st.write("Ingresa el comportamiento de compra de un cliente para ver a qué segmento pertenece.")

    c1, c2 = st.columns(2)
    with c1:
        recencia = st.number_input("Días desde su última compra", min_value=0, value=90)
        frecuencia = st.number_input("Número de pedidos realizados", min_value=1, value=1)
        monetario = st.number_input("Gasto total acumulado (USD)", min_value=0.0, value=200.0)
        ticket_prom = st.number_input("Ticket promedio por producto (USD)", min_value=0.0, value=150.0)
    with c2:
        diversidad = st.number_input("Número de categorías distintas compradas", min_value=1, value=1)
        descuento_prom = st.slider("Descuento promedio recibido", 0.0, 0.25, 0.10, step=0.01)
        riesgo_tardio_cliente = st.slider("% de sus pedidos que llegaron tarde", 0.0, 1.0, 0.5, step=0.05)

    if st.button("Clasificar cliente", type="primary"):
        es_unico = 1 if frecuencia == 1 else 0
        log_monetario = np.log1p(monetario)
        log_ticket = np.log1p(ticket_prom)

        entrada_rfm = pd.DataFrame([{
            'recencia_dias': recencia, 'frecuencia': frecuencia,
            'log_monetario_total': log_monetario, 'log_ticket_promedio': log_ticket,
            'diversidad_categorias': diversidad, 'descuento_promedio': descuento_prom,
            'riesgo_entrega_tardia': riesgo_tardio_cliente, 'es_comprador_unico': es_unico
        }])
        entrada_escalada = art['scaler_rfm'].transform(entrada_rfm)
        cluster = art['kmeans'].predict(entrada_escalada)[0]
        segmento = art['mapa_clusters_segmento'].get(cluster, "Desconocido")

        st.metric("Segmento asignado", segmento)

        descripciones = {
            'VIP - Alto valor': "Cliente de alto valor: compra seguido, gasta mucho, explora muchas categorías. Prioriza retención y beneficios exclusivos.",
            'Recurrente inactivo': "Cliente que compraba con regularidad pero lleva tiempo sin volver. Buen candidato para campaña de reactivación.",
            'Nuevo - compra inicial decente': "Cliente reciente con una compra de valor razonable. Candidato a convertir en recurrente.",
            'Nuevo - compra de prueba': "Cliente reciente con compra de bajo valor, posible prueba del servicio. Requiere incentivos para una segunda compra."
        }
        st.info(descripciones.get(segmento, ""))