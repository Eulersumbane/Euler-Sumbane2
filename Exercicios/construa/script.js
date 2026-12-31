// Número que recebe os pedidos (formato internacional, sem + nem espaços)
const NUMERO = "258845940649";

// Avisa o CSS de que o JavaScript está a funcionar
document.documentElement.classList.add("js");

// 1. Menu hambúrguer
const hamburger = document.querySelector(".hamburger");
const menu = document.querySelector("nav");

hamburger.addEventListener("click", () => {
  const aberto = menu.classList.toggle("aberto");
  hamburger.setAttribute("aria-expanded", aberto);
});

// Fecha o menu depois de escolher uma opção
menu.querySelectorAll("a").forEach((link) => {
  link.addEventListener("click", () => {
    menu.classList.remove("aberto");
    hamburger.setAttribute("aria-expanded", false);
  });
});

// 2. Cartões marcam o serviço e levam ao formulário
document.querySelectorAll(".card").forEach((cartao) => {
  cartao.addEventListener("click", () => {
    const caixa = document.querySelector(`input[value="${cartao.dataset.servico}"]`);
    if (!caixa) return;
    caixa.checked = true;
    document.querySelector("#orcamento").scrollIntoView();
  });
});

// 3. Galeria: ampliar foto
const visor = document.querySelector("#visor");
const fotoGrande = visor.querySelector("img");

document.querySelectorAll(".foto img").forEach((img) => {
  img.parentElement.addEventListener("click", () => {
    fotoGrande.src = img.src;
    fotoGrande.alt = img.alt;
    visor.showModal();
  });
});

document.querySelector("#fechar").addEventListener("click", () => visor.close());

// 4. Formulário: montar a mensagem e abrir o WhatsApp
const form = document.querySelector("#form-orcamento");
const erro = document.querySelector("#erro");

form.addEventListener("submit", (evento) => {
  evento.preventDefault(); // não deixa a página recarregar

  const nome = document.querySelector("#nome").value.trim();
  const bairro = document.querySelector("#bairro").value.trim();
  const descricao = document.querySelector("#descricao").value.trim();

  // Junta todas as caixas marcadas numa lista
  const marcadas = document.querySelectorAll('input[name="servico"]:checked');
  const servicos = Array.from(marcadas).map((caixa) => caixa.value);

  if (!nome || !bairro || !descricao) {
    erro.textContent = "Preencha o nome, o bairro e a descrição.";
    return;
  }
  if (servicos.length === 0) {
    erro.textContent = "Escolha pelo menos um serviço.";
    return;
  }
  erro.textContent = "";

  const mensagem =
    `Olá! Quero pedir um orçamento.\n\n` +
    `Nome: ${nome}\n` +
    `Bairro: ${bairro}\n` +
    `Serviços:\n- ${servicos.join("\n- ")}\n` +
    `Descrição: ${descricao}`;

  // encodeURIComponent prepara espaços, acentos e quebras de linha para o link
  const link = `https://wa.me/${NUMERO}?text=${encodeURIComponent(mensagem)}`;
  window.open(link, "_blank");
});
