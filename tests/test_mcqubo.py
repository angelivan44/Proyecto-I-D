"""Pruebas unitarias numéricas y de casos borde."""
import numpy as np
import pytest
import torch

from mcqubo import exacto, ingesta, qaoa, qubo, recocido


def _caso():
    inst = qubo.caso_pa1()
    r, pi = np.array([0.0, 20.0, 40.0]), np.array([0.3, 0.5, 0.2])
    mom = ingesta.reducir(r, pi, inst.demanda)
    q, const = qubo.construir(inst, mom)
    return inst, r, pi, mom, q, const


def test_qubo_coincide_con_el_calculo_directo_en_los_64_estados():
    inst, r, pi, _, q, const = _caso()
    x = exacto.todos_los_estados(inst.n)
    directo = qubo.costo_directo(inst, r, pi, x)
    assert np.max(np.abs(qubo.energia(q, x) + const - directo) / directo) < 1e-12


def test_optimo_del_caso_pa1():
    inst, _, _, _, q, const = _caso()
    x, e = exacto.fuerza_bruta(q)
    assert np.allclose(inst.potencias(x), [60.0, 20.0, 0.0])
    assert e + const == pytest.approx(2300.0)


def test_el_tamano_no_depende_de_los_escenarios():
    inst = qubo.caso_pa1()
    for s in (3, 1000, 100_000):
        r, pi = ingesta.escenarios_sinteticos(s, 40.0, 1)
        q, _ = qubo.construir(inst, ingesta.reducir(r, pi, inst.demanda))
        assert q.shape == (6, 6)


@pytest.mark.parametrize("g,k,semilla", [(3, 2, 1), (4, 3, 2), (4, 4, 3), (5, 3, 4)])
def test_programacion_dinamica_coincide_con_fuerza_bruta(g, k, semilla):
    inst = qubo.instancia_aleatoria(g, k, semilla)
    r, pi = ingesta.escenarios_sinteticos(500, 0.2 * inst.demanda, semilla)
    mom = ingesta.reducir(r, pi, inst.demanda)
    q, _ = qubo.construir(inst, mom)
    _, e_fb = exacto.fuerza_bruta(q)
    x_pd, e_pd = exacto.programacion_dinamica(inst, mom)
    assert e_pd == pytest.approx(e_fb, rel=1e-12)
    assert qubo.energia(q, x_pd) == pytest.approx(e_fb, rel=1e-12)


def test_reducir_rechaza_entradas_invalidas():
    with pytest.raises(ValueError):
        ingesta.reducir(np.array([]), np.array([]), 100.0)
    with pytest.raises(ValueError):
        ingesta.reducir(np.array([1.0, 2.0]), np.array([0.5, 0.6]), 100.0)
    with pytest.raises(ValueError):
        ingesta.reducir(np.array([1.0, 2.0]), np.array([1.0]), 100.0)


def test_un_solo_escenario_es_el_caso_determinista():
    inst = qubo.caso_pa1()
    mom = ingesta.reducir(np.array([20.0]), np.array([1.0]), inst.demanda)
    q, const = qubo.construir(inst, mom)
    x, e = exacto.fuerza_bruta(q)
    assert inst.potencias(x).sum() == pytest.approx(80.0)
    assert e + const == pytest.approx(60 * 20 + 20 * 35)


def test_estados_extremos_sin_nan():
    inst, r, pi, _, q, const = _caso()
    for x in (np.zeros(6), np.ones(6)):
        e = qubo.energia(q, x) + const
        assert np.isfinite(e)
        assert e == pytest.approx(qubo.costo_directo(inst, r, pi, x)[0])


def test_recocido_secuencial_y_paralelo_encuentran_el_optimo_de_6_qubits():
    _, _, _, _, q, _ = _caso()
    _, optimo = exacto.fuerza_bruta(q)
    sec = recocido.secuencial_cpu(q, barridos=40, cadenas=10, semilla=1)
    par = recocido.paralelo_gpu(q, barridos=20, cadenas=8, temperaturas=8, semilla=1, dev=torch.device("cpu"))
    assert sec.energia.min() == pytest.approx(optimo)
    assert par.energia.min() == pytest.approx(optimo)
    assert np.all(np.diff(par.historia, axis=0) <= 1e-9)      # el mejor valor nunca empeora


def test_qaoa_conserva_la_norma_y_el_mezclador_frio_es_el_mezclador_x():
    _, _, _, _, q, _ = _caso()
    sim = qaoa.Simulador(exacto.energias(q))
    theta = qaoa.angulos_iniciales(None, 6, 0.25)
    prob = sim.distribucion(np.array([0.4, 0.7, 0.3, 0.2]), theta)
    assert float(prob.sum()) == pytest.approx(1.0, abs=1e-12)
    uniforme = sim.distribucion(np.array([0.0, 0.9]), theta)   # sin capa de costo, la uniforme no cambia
    assert torch.allclose(uniforme, torch.full_like(uniforme, 1 / 64), atol=1e-12)


def test_arranque_caliente_sin_capas_concentra_en_el_candidato():
    _, _, _, _, q, _ = _caso()
    x, _ = exacto.fuerza_bruta(q)
    sim = qaoa.Simulador(exacto.energias(q))
    theta = qaoa.angulos_iniciales(x, 6, 0.1)
    prob = sim.distribucion(np.array([0.0, 0.0]), theta).numpy()
    indice = int((x * 2 ** np.arange(6)).sum())
    assert prob[indice] == pytest.approx(0.9 ** 6)


def test_ruido_total_devuelve_la_uniforme():
    prob = np.zeros(64)
    prob[5] = 1.0
    assert np.allclose(qaoa.con_ruido(prob, 6, 1, 1.0, 0.0), 1 / 64)
    assert np.allclose(qaoa.con_ruido(prob, 6, 1, 0.0, 0.0), prob)
