<script setup>
import { reactive } from "vue";

defineProps({ busy: Boolean, canAsk: Boolean, hasAdapter: Boolean });
const emit = defineEmits(["ask", "search"]);

const query = reactive({ question: "", method: "hybrid+rerank", k: 4, variant: "compare" });
const methods = [
  ["hybrid+rerank", "гибридный + реранкер"],
  ["hybrid", "гибридный"],
  ["dense", "векторный"],
  ["bm25", "BM25"],
];

const payload = () => ({ ...query, question: query.question.trim() });
</script>

<template>
  <form @submit.prevent="emit('ask', payload())">
    <textarea v-model="query.question" rows="3" minlength="5" maxlength="1000" required
              placeholder="Например: How does the sulfate balance affect the compressive strength?" />
    <div class="controls">
      <label>Поиск
        <select v-model="query.method">
          <option v-for="[value, label] in methods" :key="value" :value="value">{{ label }}</option>
        </select>
      </label>
      <label>Документов <input v-model.number="query.k" type="number" min="1" max="10"></label>
      <label>Модель
        <select v-model="query.variant">
          <option value="compare" :disabled="!hasAdapter">сравнить базовую и LoRA</option>
          <option value="lora" :disabled="!hasAdapter">с LoRA</option>
          <option value="base">базовая</option>
        </select>
      </label>
      <button type="submit" :disabled="busy || !canAsk">{{ busy ? "Думаю…" : "Спросить" }}</button>
      <button type="button" class="secondary" :disabled="busy || query.question.trim().length < 5"
              @click="emit('search', payload())">Только поиск</button>
    </div>
  </form>
</template>
