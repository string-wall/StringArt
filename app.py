import streamlit as st
import numpy as np
import matplotlib.image as mpimg
from PIL import Image
import io
from skimage.transform import resize
from generate import generate_string_art, largest_square, create_rectangle_nail_positions, create_circle_nail_positions, rgb2gray

st.set_page_config(page_title="String Art Generator", page_icon="🎨", layout="wide")

st.title("🎨 Gerador de String Art")
st.markdown("""
Crie arte com cordas conectando pregos ao redor de uma imagem!
Este algoritmo reconstrói imagens usando uma corda contínua conectando pregos posicionados no perímetro.
""")

# Sidebar com controles
st.sidebar.header("⚙️ Configurações")

# Upload de imagem
uploaded_file = st.sidebar.file_uploader(
    "📤 Faça upload de uma imagem",
    type=['png', 'jpg', 'jpeg'],
    help="Selecione uma imagem para converter em String Art"
)

# Parâmetros básicos
st.sidebar.subheader("Parâmetros Básicos")

# Dimensão em centímetros (convertendo para pixels com DPI 300 = 118.11 pixels/cm)
DPI = 300
CM_TO_PIXELS = DPI / 2.54  # ~118.11 pixels por centímetro

side_len_cm = st.sidebar.slider(
    "Dimensão da saída (cm)",
    min_value=1.0,
    max_value=50.0,
    value=32.0,
    step=0.5,
    help="Tamanho da imagem de saída em centímetros"
)
side_len = int(side_len_cm * CM_TO_PIXELS)
st.sidebar.caption(f"📐 Dimensão em pixels: {side_len} px")

# Força da corda em milímetros
export_strength_mm = st.sidebar.slider(
    "Força da corda (mm)",
    min_value=0.01,
    max_value=2.0,
    value=0.7,
    step=0.01,
    help="Espessura/intensidade da corda em milímetros"
)
# Converter mm para escala 0-1 (assumindo que 1.2 mm = 1.0 na escala)
export_strength = export_strength_mm / 1.2
st.sidebar.caption(f"💪 Força da corda (escala): {export_strength:.3f}")

# Quantidade de pregos
desired_nails = st.sidebar.number_input(
    "Quantidade de pregos",
    min_value=50,
    max_value=1000,
    value=200,
    step=10,
    help="Número desejado de pregos ao redor da imagem"
)

# Espessura do prego
nail_thickness_mm = st.sidebar.number_input(
    "Espessura do prego (mm)",
    min_value=0.1,
    max_value=5.0,
    value=1.0,
    step=0.1,
    help="Espessura do prego em milímetros (para visualização)"
)
st.sidebar.caption(f"📌 Espessura do prego: {nail_thickness_mm} mm")

# Parâmetros avançados
st.sidebar.subheader("Parâmetros Avançados")

use_limit = st.sidebar.checkbox("Limitar número de iterações", value=False)
min_iterations = None
max_iterations = None
pull_amount = None

if use_limit:
    min_iterations = st.sidebar.number_input(
        "Mínimo de iterações",
        min_value=100,
        max_value=100000,
        value=2500,
        step=100,
        help="Número mínimo de iterações que o algoritmo deve executar"
    )
    
    max_iterations = st.sidebar.number_input(
        "Máximo de iterações",
        min_value=100,
        max_value=100000,
        value=10000,
        step=500,
        help="Número máximo de iterações do algoritmo"
    )
    
    # Validar que máximo >= mínimo
    if max_iterations < min_iterations:
        st.sidebar.warning("⚠️ Máximo deve ser maior ou igual ao mínimo!")
        max_iterations = min_iterations
    
    # pull_amount será usado como máximo, mas o algoritmo precisa respeitar o mínimo também
    pull_amount = max_iterations

use_random = st.sidebar.checkbox("Usar seleção aleatória de pregos", value=False)
random_nails = None
if use_random:
    random_nails = st.sidebar.number_input(
        "Número de pregos aleatórios",
        min_value=10,
        max_value=200,
        value=50,
        step=10,
        help="Número de pregos aleatórios para considerar a cada iteração (acelera o processo)"
    )

# Opções de formato
st.sidebar.subheader("Opções de Formato")

rect = st.sidebar.checkbox("Usar retângulo ao invés de círculo", value=False)

if rect:
    radius1_multiplier = 1.0
    radius2_multiplier = 1.0
else:
    radius1_multiplier = st.sidebar.slider(
        "Multiplicador do raio 1 (elipse)",
        min_value=0.5,
        max_value=2.0,
        value=1.0,
        step=0.1
    )
    radius2_multiplier = st.sidebar.slider(
        "Multiplicador do raio 2 (elipse)",
        min_value=0.5,
        max_value=2.0,
        value=1.0,
        step=0.1
    )

# Função para calcular nail_step baseado na quantidade desejada de pregos
def calculate_nail_step(shape, desired_nails, rect, radius1_multiplier=1, radius2_multiplier=1):
    """Calcula o nail_step necessário para obter exatamente (ou o mais próximo possível) da quantidade desejada de pregos"""
    best_step = 1
    best_diff = float('inf')
    
    if rect:
        height, width = shape
        # Calcular número máximo de pregos possível (step=1)
        max_nails = len(create_rectangle_nail_positions(shape, 1))
        
        # Estimar step inicial baseado na proporção
        estimated_step = max(1, max_nails // desired_nails)
        
        # Testar uma faixa muito ampla para garantir que encontramos o melhor valor
        # Começar de 1 até um valor que garanta menos pregos que o desejado
        # Mas garantir que testamos pelo menos até um step que dê aproximadamente metade dos pregos desejados
        min_step = 1
        # Calcular step máximo: queremos pelo menos metade dos pregos desejados
        max_step_calc = max_nails // max(1, desired_nails // 2)
        max_step = min(500, max(max_step_calc, estimated_step * 4, 50))  # Garantir pelo menos 50 steps testados
        
        # Testar todos os steps possíveis e encontrar o mais próximo
        for step in range(min_step, max_step + 1):
            nails = create_rectangle_nail_positions(shape, step)
            num_nails = len(nails)
            diff = abs(num_nails - desired_nails)
            if diff < best_diff:
                best_diff = diff
                best_step = step
                if diff == 0:  # Encontrou exatamente o número desejado
                    return step
    else:
        # Para círculo
        height, width = shape
        radius = min(height, width) // 2 - 1
        
        # Primeiro, obter o número total de pontos no perímetro (step=1)
        test_nails = create_circle_nail_positions(shape, 1, radius1_multiplier, radius2_multiplier)
        max_nails = len(test_nails)
        
        # Estimar step inicial
        estimated_step = max(1, max_nails // desired_nails)
        
        # Testar uma faixa muito ampla para garantir que encontramos o melhor valor
        min_step = 1
        # Calcular step máximo: queremos pelo menos metade dos pregos desejados
        max_step_calc = max_nails // max(1, desired_nails // 2)
        max_step = min(500, max(max_step_calc, estimated_step * 4, 50))  # Garantir pelo menos 50 steps testados
        
        # Testar todos os steps possíveis e encontrar o mais próximo
        for step in range(min_step, max_step + 1):
            nails = create_circle_nail_positions(shape, step, radius1_multiplier, radius2_multiplier)
            num_nails = len(nails)
            diff = abs(num_nails - desired_nails)
            if diff < best_diff:
                best_diff = diff
                best_step = step
                if diff == 0:  # Encontrou exatamente o número desejado
                    return step
    
    return best_step

rgb_mode = st.sidebar.checkbox("Modo RGB (colorido)", value=False)
wb_mode = st.sidebar.checkbox("Corda branca em fundo preto", value=False)

# Variáveis para armazenar a imagem processada (estado antes da geração)
img_processed_final = None

# Botão de processamento
process_button = st.sidebar.button("🚀 Gerar String Art", type="primary", use_container_width=True)

# Área principal
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("📷 Imagem Original")
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, use_container_width=True)
        
        # Converter para numpy array
        img_array = np.array(image)
        if img_array.dtype != np.float64:
            if np.max(img_array) > 1:
                img_array = img_array.astype(np.float64) / 255.0
        
        # Processar imagem para mostrar o estado antes da geração
        if img_array is not None:
            try:
                # Replicar exatamente o processamento feito em generate_string_art
                img_temp = img_array.copy()
                
                # Normalizar se necessário
                if np.any(img_temp > 100):
                    img_temp = img_temp / 255
                
                # Aplicar largest_square e resize (se radius multipliers são 1)
                # Isso replica exatamente o que acontece em generate_string_art
                if radius1_multiplier == 1 and radius2_multiplier == 1:
                    img_temp = largest_square(img_temp)
                    img_temp = resize(img_temp, (300, 300))
                # Se os multiplicadores não são 1, a imagem não é cortada nem redimensionada
                
                # Se não for RGB, converter para escala de cinza e aplicar multiplicador 0.9
                if not rgb_mode:
                    if len(img_temp.shape) == 3:
                        img_temp = rgb2gray(img_temp)
                    img_temp = img_temp * 0.9
                
                # Armazenar para exibição
                img_processed_final = img_temp.copy()
                
                # Preparar para exibição (0-255, uint8)
                if img_processed_final.max() <= 1.0:
                    img_processed_display = (np.clip(img_processed_final, 0, 1) * 255).astype(np.uint8)
                else:
                    img_processed_display = np.clip(img_processed_final, 0, 255).astype(np.uint8)
                
                # Se for escala de cinza, converter para RGB para exibição
                if len(img_processed_display.shape) == 2:
                    img_processed_display = np.stack([img_processed_display] * 3, axis=-1)
                elif len(img_processed_display.shape) == 3 and img_processed_display.shape[2] == 4:
                    # Se for RGBA, converter para RGB
                    img_processed_display = img_processed_display[:, :, :3]
            except Exception as e:
                img_processed_final = None
                img_processed_display = None
        else:
            img_processed_final = None
            img_processed_display = None
    else:
        st.info("👆 Faça upload de uma imagem na barra lateral para começar")
        img_array = None
        img_processed_final = None
        img_processed_display = None

with col2:
    st.subheader("✂️ Imagem Processada")
    if uploaded_file is not None and img_processed_display is not None:
        st.image(img_processed_display, use_container_width=True)
        if rgb_mode:
            st.caption("Imagem processada (RGB) - estado antes da geração")
        else:
            st.caption("Imagem processada (escala de cinza × 0.9) - estado antes da geração")
    elif uploaded_file is not None:
        st.info("Processando...")
    else:
        st.info("Aguardando imagem...")

with col3:
    st.subheader("🎨 Resultado String Art")
    
    if process_button and uploaded_file is not None:
        with st.spinner("Processando... Isso pode levar alguns minutos..."):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            iterations_count = [0]  # Usar lista para poder modificar dentro da função
            checkpoint_images = {}  # Armazenar imagens dos checkpoints
            checkpoint_data = {}  # Armazenar dados dos checkpoints (para RGB)
            checkpoint_nails = {}  # Armazenar nails de cada checkpoint
            
            def progress_callback(message):
                if isinstance(message, int):
                    iterations_count[0] = message
                    status_text.text(f"Iteração {message}...")
                    # Atualizar barra de progresso se tivermos limite
                    if pull_amount:
                        progress_bar.progress(min(message / pull_amount, 1.0))
                else:
                    status_text.text(str(message))
            
            # Função para gerar imagem intermediária
            def generate_checkpoint_image(iteration_checkpoint, pull_order_checkpoint, nails_checkpoint, 
                                         shape_checkpoint, side_len_checkpoint, export_strength_checkpoint,
                                         radius1_mult_checkpoint, radius2_mult_checkpoint, wb_checkpoint, rgb_checkpoint,
                                         channel_name=None):
                """Gera imagem intermediária a partir do pull_order atual"""
                from generate import pull_order_to_array_bw, pull_order_to_array_rgb, scale_nails, init_canvas
                
                image_dimens = int(side_len_checkpoint * radius1_mult_checkpoint), int(side_len_checkpoint * radius2_mult_checkpoint)
                
                if rgb_checkpoint:
                    # Para RGB, precisamos dos 3 pull_orders (r, g, b)
                    # Armazenar o pull_order do canal atual
                    if iteration_checkpoint not in checkpoint_data:
                        checkpoint_data[iteration_checkpoint] = {}
                    checkpoint_data[iteration_checkpoint][channel_name] = pull_order_checkpoint
                    
                    # Se já temos os 3 canais, gerar a imagem
                    if len(checkpoint_data[iteration_checkpoint]) == 3:
                        pull_orders = [
                            checkpoint_data[iteration_checkpoint].get('r', pull_order_checkpoint),
                            checkpoint_data[iteration_checkpoint].get('g', pull_order_checkpoint),
                            checkpoint_data[iteration_checkpoint].get('b', pull_order_checkpoint)
                        ]
                        color_image_dimens = int(side_len_checkpoint * radius1_mult_checkpoint), int(side_len_checkpoint * radius2_mult_checkpoint), 3
                        blank = init_canvas(color_image_dimens, black=wb_checkpoint)
                        scaled_nails = scale_nails(
                            color_image_dimens[1] / shape_checkpoint[1],
                            color_image_dimens[0] / shape_checkpoint[0],
                            nails_checkpoint
                        )
                        result = pull_order_to_array_rgb(
                            pull_orders,
                            blank,
                            scaled_nails,
                            (np.array((1., 0., 0.,)), np.array((0., 1., 0.,)), np.array((0., 0., 1.,))),
                            export_strength_checkpoint if wb_checkpoint else -export_strength_checkpoint
                        )
                        checkpoint_images[iteration_checkpoint] = result
                        # Notificar que a imagem foi gerada
                        if progress_callback:
                            progress_callback(f"Checkpoint {iteration_checkpoint} iterações: imagem RGB gerada")
                    return None
                else:
                    blank = init_canvas(image_dimens, black=wb_checkpoint)
                    scaled_nails = scale_nails(
                        image_dimens[1] / shape_checkpoint[1],
                        image_dimens[0] / shape_checkpoint[0],
                        nails_checkpoint
                    )
                    result = pull_order_to_array_bw(
                        pull_order_checkpoint,
                        blank,
                        scaled_nails,
                        export_strength_checkpoint if wb_checkpoint else -export_strength_checkpoint
                    )
                    checkpoint_images[iteration_checkpoint] = result
                    # Notificar que a imagem foi gerada
                    if progress_callback:
                        progress_callback(f"Checkpoint {iteration_checkpoint} iterações: imagem gerada")
                    return result
            
            # Definir checkpoints
            checkpoints = [2500, 3000, 3500]
            checkpoint_callback_data = {'current_channel': None}  # Para rastrear qual canal está sendo processado
            
            def checkpoint_callback_func(iteration, str_pic_checkpoint, pull_order_checkpoint, nails_checkpoint):
                """Callback chamado em cada checkpoint"""
                channel = checkpoint_callback.get('current_channel', 'r')
                # Armazenar nails para uso posterior
                checkpoint_nails[iteration] = nails_checkpoint
                # Atualizar status
                status_text.text(f"📸 Checkpoint: {iteration} iterações alcançadas...")
                generate_checkpoint_image(
                    iteration, pull_order_checkpoint, nails_checkpoint,
                    shape, side_len, export_strength,
                    radius1_multiplier, radius2_multiplier, wb_mode, rgb_mode,
                    channel_name=channel if rgb_mode else None
                )
            
            checkpoint_callback = {
                'checkpoints': checkpoints,
                'callback': checkpoint_callback_func,
                'current_channel': None  # Será atualizado pelo generate_string_art
            }
            
            try:
                # Calcular nail_step baseado na quantidade desejada de pregos
                LONG_SIDE = 300
                img_temp = img_array.copy()
                if np.any(img_temp > 100):
                    img_temp = img_temp / 255
                if radius1_multiplier == 1 and radius2_multiplier == 1:
                    img_temp = largest_square(img_temp)
                    img_temp = resize(img_temp, (LONG_SIDE, LONG_SIDE))
                
                shape = (len(img_temp), len(img_temp[0]))
                
                # Usar exatamente a quantidade de pregos informada
                status_text.text(f"Configurando exatamente {desired_nails} pregos...")
                
                result, pull_order, total_iterations = generate_string_art(
                    input_image=img_array,
                    output_file="temp_output.png",
                    side_len=side_len,
                    export_strength=export_strength,
                    pull_amount=pull_amount,
                    min_iterations=min_iterations,
                    random_nails=random_nails,
                    radius1_multiplier=radius1_multiplier,
                    radius2_multiplier=radius2_multiplier,
                    nail_step=4,  # Valor padrão, não será usado se exact_nails for especificado
                    exact_nails=desired_nails,  # Usar exatamente a quantidade informada
                    wb=wb_mode,
                    rgb=rgb_mode,
                    rect=rect,
                    progress_callback=progress_callback,
                    checkpoint_callback=checkpoint_callback
                )
                
                # Verificar quantidade real (deve ser exatamente desired_nails)
                if rect:
                    test_nails = create_rectangle_nail_positions(shape, nail_step=1, exact_count=desired_nails)
                    actual_nails = len(test_nails)
                else:
                    test_nails = create_circle_nail_positions(shape, nail_step=1, r1_multip=radius1_multiplier, 
                                                             r2_multip=radius2_multiplier, exact_count=desired_nails)
                    actual_nails = len(test_nails)
                
                if actual_nails == desired_nails:
                    status_text.text(f"✅ Usando exatamente {actual_nails} pregos")
                else:
                    status_text.text(f"⚠ Usando {actual_nails} pregos (desejado: {desired_nails})")
                
                progress_bar.progress(1.0)
                status_text.text("✅ Processamento concluído!")
                
                # Salvar e mostrar imagens intermediárias dos checkpoints
                if checkpoint_images:
                    st.markdown("### 🎨 Progresso do Processamento")
                    checkpoint_cols = st.columns(3)
                    checkpoint_labels = ["2500 iterações", "3000 iterações", "3500 iterações"]
                    checkpoint_files = []
                    
                    for idx, checkpoint_iter in enumerate(checkpoints):
                        if checkpoint_iter in checkpoint_images:
                            checkpoint_img = checkpoint_images[checkpoint_iter]
                            
                            # Salvar imagem do checkpoint
                            checkpoint_filename = f"checkpoint_{checkpoint_iter}_iterations.png"
                            
                            # Converter para PIL Image se necessário
                            if checkpoint_img.dtype != np.uint8:
                                checkpoint_img_uint8 = (np.clip(checkpoint_img, 0, 1) * 255).astype(np.uint8)
                            else:
                                checkpoint_img_uint8 = checkpoint_img
                            
                            # Se for escala de cinza, converter para RGB
                            if len(checkpoint_img_uint8.shape) == 2:
                                checkpoint_img_uint8 = np.stack([checkpoint_img_uint8] * 3, axis=-1)
                            
                            checkpoint_pil = Image.fromarray(checkpoint_img_uint8)
                            checkpoint_pil.save(checkpoint_filename)
                            checkpoint_files.append((checkpoint_filename, checkpoint_iter))
                            
                            # Mostrar na interface
                            with checkpoint_cols[idx]:
                                st.image(checkpoint_img, use_container_width=True)
                                st.caption(f"**{checkpoint_labels[idx]}**")
                                
                                # Botão de download
                                buf = io.BytesIO()
                                checkpoint_pil.save(buf, format='PNG')
                                buf.seek(0)
                                st.download_button(
                                    label=f"📥 Baixar {checkpoint_iter} iterações",
                                    data=buf,
                                    file_name=checkpoint_filename,
                                    mime="image/png",
                                    use_container_width=True,
                                    key=f"download_checkpoint_{checkpoint_iter}"
                                )
                    
                    st.markdown("---")
                
                # Calcular espaço entre pregos em mm
                # O perímetro deve ser calculado na escala final (side_len)
                # shape é a dimensão de processamento (300x300), mas precisamos calcular na escala final
                # A imagem final tem dimensões side_len x side_len (ou side_len * multipliers)
                final_dimension = side_len
                
                if rect:
                    # Perímetro do retângulo na escala final
                    # Para retângulo, assumimos que é quadrado na escala final
                    perimeter_pixels = 4 * final_dimension
                else:
                    # Perímetro aproximado da elipse na escala final
                    radius_final = (final_dimension / 2) - 1
                    a = radius_final * radius1_multiplier
                    b = radius_final * radius2_multiplier
                    # Fórmula aproximada do perímetro da elipse: π * (3*(a+b) - sqrt((3*a+b)*(a+3*b)))
                    perimeter_pixels = np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b)))
                
                # Converter perímetro de pixels para mm
                # side_len está em pixels, side_len_cm está em cm
                pixels_per_cm = side_len / side_len_cm if side_len_cm > 0 else CM_TO_PIXELS
                perimeter_cm = perimeter_pixels / pixels_per_cm
                perimeter_mm = perimeter_cm * 10
                
                # Espaço entre pregos em mm
                if actual_nails > 0:
                    spacing_mm = perimeter_mm / actual_nails
                else:
                    spacing_mm = 0
                
                # Quantidade de iterações realizadas (usar o valor retornado pela função)
                final_iterations = total_iterations if total_iterations else (pull_amount if pull_amount else "Automático")
                
                # Mostrar resultado
                st.image(result, use_container_width=True)
                
                # Mostrar parâmetros finais
                st.markdown("### 📊 Parâmetros Finais")
                col_param1, col_param2 = st.columns(2)
                
                with col_param1:
                    st.metric("Quantidade de pregos", f"{actual_nails}")
                    st.metric("Espessura da linha", f"{export_strength_mm:.2f} mm")
                    st.metric("Espessura dos pregos", f"{nail_thickness_mm:.2f} mm")
                
                with col_param2:
                    st.metric("Espaço entre pregos", f"{spacing_mm:.2f} mm")
                    st.metric("Quantidade de iterações", f"{final_iterations}")
                    st.metric("Dimensão da imagem", f"{side_len_cm:.1f} cm")
                
                # Botão de download
                if result is not None:
                    # Converter resultado para PIL Image
                    if result.dtype != np.uint8:
                        result_uint8 = (result * 255).astype(np.uint8)
                    else:
                        result_uint8 = result
                    
                    result_pil = Image.fromarray(result_uint8)
                    
                    # Criar buffer para download
                    buf = io.BytesIO()
                    result_pil.save(buf, format='PNG')
                    buf.seek(0)
                    
                    st.download_button(
                        label="📥 Baixar resultado",
                        data=buf,
                        file_name="string_art_result.png",
                        mime="image/png",
                        use_container_width=True
                    )
                
                # Mostrar ordem dos pregos (apenas para modo preto e branco)
                if pull_order is not None and not rgb_mode:
                    with st.expander("📋 Ordem dos pregos (índices)"):
                        pull_order_str = '-'.join([str(idx) for idx in pull_order])
                        st.code(pull_order_str, language=None)
                        st.caption("Use esta sequência para replicar o resultado manualmente!")
                        
            except Exception as e:
                st.error(f"❌ Erro ao processar: {str(e)}")
                st.exception(e)
    elif process_button and uploaded_file is None:
        st.warning("⚠️ Por favor, faça upload de uma imagem primeiro!")
    else:
        st.info("👈 Configure os parâmetros e clique em 'Gerar String Art' para processar")

# Rodapé com informações
st.markdown("---")
st.markdown("""
### 📖 Sobre o Algoritmo

O algoritmo funciona da seguinte forma:
1. **Avalia** a qualidade de cada possível traçado de corda a partir do prego atual
2. **Escolhe** o melhor prego para conectar
3. **Move** para o novo prego
4. **Repete** até atingir o limite de iterações ou não encontrar melhorias

A qualidade é medida pela diferença quadrática entre os pixels da imagem original e o resultado atual.
""")
