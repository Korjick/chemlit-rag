<script setup>
import { computed } from "vue";

const props = defineProps({ answer: { type: Object, required: true } });

// Текст ответа, разбитый на куски и ссылки [n], чтобы ссылки вели к источнику
const parts = computed(() =>
  props.answer.answer.split(/(\[\d+\])/).filter(Boolean).map((text) => {
    const match = text.match(/^\[(\d+)\]$/);
    return match ? { cite: Number(match[1]), text } : { text };
  }),
);
</script>

<template>
  <div class="answer" :class="{ refused: answer.refused }">
    <div class="answer-meta">
      <strong>{{ answer.variant === "lora" ? "с LoRA" : "базовая" }}</strong> · {{ answer.model.split("/").pop() }}
      · поиск {{ Math.round(answer.search_ms) }} мс · ответ {{ (answer.generate_ms / 1000).toFixed(1) }} с
      <template v-if="answer.refused"> · отказ</template>
    </div>
    <p>
      <template v-for="(part, i) in parts" :key="i">
        <a v-if="part.cite" class="cite" :href="`#source-${part.cite}`">{{ part.text }}</a>
        <template v-else>{{ part.text }}</template>
      </template>
    </p>
  </div>
</template>
