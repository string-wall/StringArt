import numpy as np
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from skimage.draw import line_aa, ellipse_perimeter
from math import atan2
from skimage.transform import resize
from time import time
import argparse

def rgb2gray(rgb):
    return np.dot(rgb[...,:3], [0.2989, 0.5870, 0.1140])

def largest_square(image: np.ndarray) -> np.ndarray:
    short_edge = np.argmin(image.shape[:2])  # 0 = vertical <= horizontal; 1 = otherwise
    short_edge_half = image.shape[short_edge] // 2
    long_edge_center = image.shape[1 - short_edge] // 2
    if short_edge == 0:
        return image[:, long_edge_center - short_edge_half:
                        long_edge_center + short_edge_half]
    if short_edge == 1:
        return image[long_edge_center - short_edge_half:
                     long_edge_center + short_edge_half, :]

def create_rectangle_nail_positions(shape, nail_step=2, exact_count=None):
    height, width = shape

    nails_top = [(0, i) for i in range(0, width, nail_step)]
    nails_bot = [(height-1, i) for i in range(0, width, nail_step)]
    nails_right = [(i, width-1) for i in range(1, height-1, nail_step)]
    nails_left = [(i, 0) for i in range(1, height-1, nail_step)]
    nails = nails_top + nails_right + nails_bot + nails_left
    
    # Se exact_count foi especificado, selecionar exatamente essa quantidade
    if exact_count is not None and exact_count > 0:
        total_nails = len(nails)
        if exact_count >= total_nails:
            return np.array(nails)
        # Selecionar exatamente exact_count pregos de forma uniforme
        step = total_nails / exact_count
        selected_indices = [int(i * step) for i in range(exact_count)]
        nails = [nails[i] for i in selected_indices]
        return np.array(nails)

    return np.array(nails)

def create_circle_nail_positions(shape, nail_step=2, r1_multip=1, r2_multip=1, exact_count=None):
    height = shape[0]
    width = shape[1]

    centre = (height // 2, width // 2)
    radius = min(height, width) // 2 - 1
    rr, cc = ellipse_perimeter(centre[0], centre[1], int(radius*r1_multip), int(radius*r2_multip))
    nails = list(set([(rr[i], cc[i]) for i in range(len(cc))]))
    nails.sort(key=lambda c: atan2(c[0] - centre[0], c[1] - centre[1]))
    
    # Se exact_count foi especificado, selecionar exatamente essa quantidade
    if exact_count is not None and exact_count > 0:
        total_nails = len(nails)
        if exact_count >= total_nails:
            return np.asarray(nails)
        # Selecionar exatamente exact_count pregos de forma uniforme
        step = total_nails / exact_count
        selected_indices = [int(i * step) for i in range(exact_count)]
        nails = [nails[i] for i in selected_indices]
        return np.asarray(nails)
    
    # Comportamento original com nail_step
    nails = nails[::nail_step]
    return np.asarray(nails)

def init_canvas(shape, black=False):
    if black:
        return np.zeros(shape)
    else:
        return np.ones(shape)

def get_aa_line(from_pos, to_pos, str_strength, picture):
    rr, cc, val = line_aa(from_pos[0], from_pos[1], to_pos[0], to_pos[1])
    line = picture[rr, cc] + str_strength * val
    line = np.clip(line, a_min=0, a_max=1)

    return line, rr, cc

def find_best_nail_position(current_position, nails, str_pic, orig_pic, str_strength, random_nails=None):

    best_cumulative_improvement = -99999
    best_nail_position = None
    best_nail_idx = None
    
    if random_nails != None:
        nail_ids = np.random.choice(range(len(nails)), size=random_nails, replace=False)
        nails_and_ids = list(zip(nail_ids, nails[nail_ids]))
    else:
        nails_and_ids = enumerate(nails)

    for nail_idx, nail_position in nails_and_ids:

        overlayed_line, rr, cc = get_aa_line(current_position, nail_position, str_strength, str_pic)

        before_overlayed_line_diff = np.abs(str_pic[rr, cc] - orig_pic[rr, cc])**2
        after_overlayed_line_diff = np.abs(overlayed_line - orig_pic[rr, cc])**2

        cumulative_improvement =  np.sum(before_overlayed_line_diff - after_overlayed_line_diff)

        if cumulative_improvement >= best_cumulative_improvement:
            best_cumulative_improvement = cumulative_improvement
            best_nail_position = nail_position
            best_nail_idx = nail_idx

    return best_nail_idx, best_nail_position, best_cumulative_improvement

def create_art(nails, orig_pic, str_pic, str_strength, i_limit=None, i_min=None, random_nails=None, progress_callback=None, checkpoint_callback=None):

    start = time()
    iter_times = []

    current_position = nails[0]
    pull_order = [0]

    i = 0
    fails = 0
    while True:
        start_iter = time()

        i += 1
        
        # Chamar checkpoint callback se fornecido
        if checkpoint_callback and i in checkpoint_callback.get('checkpoints', []):
            checkpoint_callback['callback'](i, str_pic.copy(), pull_order.copy(), nails)
        
        if i%500 == 0:
            if progress_callback:
                progress_callback(i)
            else:
                print(f"Iteration {i}")
        
        # Verificar limites de iterações
        # Primeiro verificar se atingiu o máximo
        if i_limit is not None and i > i_limit:
            break
        
        # Se tem mínimo e ainda não atingiu, não pode parar mesmo com fails
        if i_min is not None and i < i_min:
            fails = 0  # Resetar contador de fails até atingir o mínimo
        
        idx, best_nail_position, best_cumulative_improvement = find_best_nail_position(current_position, nails,
                                                                                       str_pic, orig_pic, str_strength, random_nails)

        if best_cumulative_improvement <= 0:
            fails += 1
            # Se ainda não atingiu o mínimo, continuar mesmo com fails
            if i_min is not None and i < i_min:
                continue
            # Se já atingiu o mínimo (ou não tem mínimo), verificar se pode parar
            if i_limit == None:
                if fails >= 3:
                    break
            else:
                if fails >= 3:
                    break
            continue

        pull_order.append(idx)
        best_overlayed_line, rr, cc = get_aa_line(current_position, best_nail_position, str_strength, str_pic)
        str_pic[rr, cc] = best_overlayed_line

        current_position = best_nail_position
        iter_times.append(time() - start_iter)

    elapsed_time = time() - start
    avg_iter_time = np.mean(iter_times) if iter_times else 0
    if not progress_callback:
        print(f"Time: {elapsed_time}")
        print(f"Avg iteration time: {avg_iter_time}")
    
    # Chamar callback final com o número total de iterações
    if progress_callback:
        progress_callback(i)
    
    return pull_order, i  # Retornar também o número de iterações


def scale_nails(x_ratio, y_ratio, nails):
    return [(int(y_ratio*nail[0]), int(x_ratio*nail[1])) for nail in nails]


def pull_order_to_array_bw(order, canvas, nails, strength):
    # Draw a black and white pull order on the defined resolution

    for pull_start, pull_end in zip(order, order[1:]):  # pairwise iteration
        rr, cc, val = line_aa(nails[pull_start][0], nails[pull_start][1],
                              nails[pull_end][0], nails[pull_end][1])
        canvas[rr, cc] += val * strength

    return np.clip(canvas, a_min=0, a_max=1)


def pull_order_to_array_rgb(orders, canvas, nails, colors, strength):
    color_order_iterators = [iter(zip(order, order[1:])) for order in orders]
    for _ in range(len(orders[0]) - 1):
        # pull colors alternately
        for color_idx, iterator in enumerate(color_order_iterators):
            pull_start, pull_end = next(iterator)
            rr_aa, cc_aa, val_aa = line_aa(
                nails[pull_start][0], nails[pull_start][1],
                nails[pull_end][0], nails[pull_end][1]
            )

            val_aa_colored = np.zeros((val_aa.shape[0], len(colors)))
            for idx in range(len(val_aa)):
                val_aa_colored[idx] = np.full(len(colors), val_aa[idx])

            canvas[rr_aa, cc_aa] += colors[color_idx] * val_aa_colored * strength

            # rr, cc = line(
            #     nails[pull_start][0], nails[pull_start][1],
            #     nails[pull_end][0], nails[pull_end][1]
            # )
            # canvas[rr, cc] = colors[color_idx]
    return np.clip(canvas, a_min=0, a_max=1)

def generate_string_art(input_image, output_file="output.png", side_len=300, export_strength=0.1,
                        pull_amount=None, min_iterations=None, random_nails=None, radius1_multiplier=1, radius2_multiplier=1,
                        nail_step=4, exact_nails=None, wb=False, rgb=False, rect=False, progress_callback=None,
                        checkpoint_callback=None):
    """
    Função principal para gerar String Art a partir de uma imagem.
    
    Args:
        input_image: numpy array da imagem de entrada (normalizada 0-1)
        output_file: caminho do arquivo de saída
        side_len: dimensão da imagem de saída
        export_strength: força da corda na saída (0-1)
        pull_amount: número máximo de iterações (None = até não melhorar)
        min_iterations: número mínimo de iterações (None = sem mínimo)
        random_nails: número de pregos aleatórios para considerar (None = todos)
        radius1_multiplier: multiplicador do raio 1 (para elipse)
        radius2_multiplier: multiplicador do raio 2 (para elipse)
        nail_step: passo entre pregos (usado apenas se exact_nails não for especificado)
        exact_nails: quantidade exata de pregos desejada (se especificado, ignora nail_step)
        wb: True para corda branca em fundo preto
        rgb: True para saída colorida
        rect: True para pregos em retângulo (False = círculo)
        progress_callback: função callback para progresso (recebe número da iteração)
    
    Returns:
        tuple: (imagem resultante, ordem dos pregos)
    """
    LONG_SIDE = 300

    img = input_image.copy()
    
    if np.any(img>100):
        img = img / 255
    
    if radius1_multiplier == 1 and radius2_multiplier == 1:
        img = largest_square(img)
        img = resize(img, (LONG_SIDE, LONG_SIDE))

    shape = ( len(img), len(img[0]) )

    # Se exact_nails foi especificado, usar exatamente essa quantidade
    # Caso contrário, usar nail_step como antes
    # Se exact_nails foi especificado, usar exatamente essa quantidade
    if exact_nails is not None:
        if rect:
            nails = create_rectangle_nail_positions(shape, nail_step=1, exact_count=exact_nails)
        else:
            nails = create_circle_nail_positions(shape, nail_step=1, r1_multip=radius1_multiplier, 
                                                r2_multip=radius2_multiplier, exact_count=exact_nails)
    else:
        # Comportamento original com nail_step
        if rect:
            nails = create_rectangle_nail_positions(shape, nail_step)
        else:
            nails = create_circle_nail_positions(shape, nail_step, radius1_multiplier, radius2_multiplier)

    if progress_callback:
        progress_callback(f"Quantidade de pregos: {len(nails)}")
    
    if rgb:
        iteration_strength = 0.1 if wb else -0.1

        r = img[:,:,0]
        g = img[:,:,1]
        b = img[:,:,2]
        
        # Criar checkpoint callback modificado para rastrear o canal
        if checkpoint_callback:
            original_callback = checkpoint_callback['callback']
            def rgb_checkpoint_wrapper(iter, str_pic, pull_order, nails):
                # Modificar o callback para incluir informação do canal
                checkpoint_callback['current_channel'] = 'r'
                original_callback(iter, str_pic, pull_order, nails)
            checkpoint_callback_r = {'checkpoints': checkpoint_callback['checkpoints'], 'callback': rgb_checkpoint_wrapper}
            
            def rgb_checkpoint_wrapper_g(iter, str_pic, pull_order, nails):
                checkpoint_callback['current_channel'] = 'g'
                original_callback(iter, str_pic, pull_order, nails)
            checkpoint_callback_g = {'checkpoints': checkpoint_callback['checkpoints'], 'callback': rgb_checkpoint_wrapper_g}
            
            def rgb_checkpoint_wrapper_b(iter, str_pic, pull_order, nails):
                checkpoint_callback['current_channel'] = 'b'
                original_callback(iter, str_pic, pull_order, nails)
            checkpoint_callback_b = {'checkpoints': checkpoint_callback['checkpoints'], 'callback': rgb_checkpoint_wrapper_b}
        else:
            checkpoint_callback_r = checkpoint_callback_g = checkpoint_callback_b = None
        
        str_pic_r = init_canvas(shape, black=wb)
        pull_orders_r, iterations_r = create_art(nails, r, str_pic_r, iteration_strength, i_limit=pull_amount, i_min=min_iterations,
                                  random_nails=random_nails, progress_callback=progress_callback, checkpoint_callback=checkpoint_callback_r)

        str_pic_g = init_canvas(shape, black=wb)
        pull_orders_g, iterations_g = create_art(nails, g, str_pic_g, iteration_strength, i_limit=pull_amount, i_min=min_iterations,
                                  random_nails=random_nails, progress_callback=progress_callback, checkpoint_callback=checkpoint_callback_g)

        str_pic_b = init_canvas(shape, black=wb)
        pull_orders_b, iterations_b = create_art(nails, b, str_pic_b, iteration_strength, i_limit=pull_amount, i_min=min_iterations,
                                  random_nails=random_nails, progress_callback=progress_callback, checkpoint_callback=checkpoint_callback_b)
        
        # Usar o maior número de iterações entre os três canais
        total_iterations = max(iterations_r, iterations_g, iterations_b)

        max_pulls = np.max([len(pull_orders_r), len(pull_orders_g), len(pull_orders_b)])
        pull_orders_r = pull_orders_r + [pull_orders_r[-1]] * (max_pulls - len(pull_orders_r))
        pull_orders_g = pull_orders_g + [pull_orders_g[-1]] * (max_pulls - len(pull_orders_g))
        pull_orders_b = pull_orders_b + [pull_orders_b[-1]] * (max_pulls - len(pull_orders_b))

        pull_orders = [pull_orders_r, pull_orders_g, pull_orders_b]

        color_image_dimens = int(side_len * radius1_multiplier), int(side_len * radius2_multiplier), 3
        blank = init_canvas(color_image_dimens, black=wb)

        scaled_nails = scale_nails(
            color_image_dimens[1] / shape[1],
            color_image_dimens[0] / shape[0],
            nails
        )

        result = pull_order_to_array_rgb(
            pull_orders,
            blank,
            scaled_nails,
            (np.array((1., 0., 0.,)), np.array((0., 1., 0.,)), np.array((0., 0., 1.,))),
            export_strength if wb else -export_strength
        )
        mpimg.imsave(output_file, result, cmap=plt.get_cmap("gray"), vmin=0.0, vmax=1.0)
        return result, None, total_iterations

    else:
        orig_pic = rgb2gray(img)*0.9
        
        image_dimens = int(side_len * radius1_multiplier), int(side_len * radius2_multiplier)
        if wb:
            str_pic = init_canvas(shape, black=True)
            pull_order, total_iterations = create_art(nails, orig_pic, str_pic, 0.05, i_limit=pull_amount, i_min=min_iterations,
                                   random_nails=random_nails, progress_callback=progress_callback, checkpoint_callback=checkpoint_callback)
            blank = init_canvas(image_dimens, black=True)
        else:
            str_pic = init_canvas(shape, black=False)
            pull_order, total_iterations = create_art(nails, orig_pic, str_pic, -0.05, i_limit=pull_amount, i_min=min_iterations,
                                   random_nails=random_nails, progress_callback=progress_callback, checkpoint_callback=checkpoint_callback)
            blank = init_canvas(image_dimens, black=False)

        scaled_nails = scale_nails(
            image_dimens[1] / shape[1],
            image_dimens[0] / shape[0],
            nails
        )

        result = pull_order_to_array_bw(
            pull_order,
            blank,
            scaled_nails,
            export_strength if wb else -export_strength
        )
        mpimg.imsave(output_file, result, cmap=plt.get_cmap("gray"), vmin=0.0, vmax=1.0)
        return result, pull_order, total_iterations


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Create String Art')
    parser.add_argument('-i', action="store", dest="input_file")
    parser.add_argument('-o', action="store", dest="output_file", default="output.png")
    parser.add_argument('-d', action="store", type=int, dest="side_len", default=300)
    parser.add_argument('-s', action="store", type=float, dest="export_strength", default=0.1)
    parser.add_argument('-l', action="store", type=int, dest="pull_amount", default=None)
    parser.add_argument('-r', action="store", type=int, dest="random_nails", default=None)
    parser.add_argument('-r1', action="store", type=float, dest="radius1_multiplier", default=1)
    parser.add_argument('-r2', action="store", type=float, dest="radius2_multiplier", default=1)
    parser.add_argument('-n', action="store", type=int, dest="nail_step", default=4)
    parser.add_argument('--wb', action="store_true")
    parser.add_argument('--rgb', action="store_true")
    parser.add_argument('--rect', action="store_true")

    args = parser.parse_args()

    img = mpimg.imread(args.input_file)
    result, pull_order = generate_string_art(
        img, args.output_file, args.side_len, args.export_strength,
        args.pull_amount, args.random_nails, args.radius1_multiplier, args.radius2_multiplier,
        args.nail_step, args.wb, args.rgb, args.rect
    )
    
    if pull_order:
        print(f"Thread pull order by nail index:\n{'-'.join([str(idx) for idx in pull_order])}")

