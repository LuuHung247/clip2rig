import { useState } from 'react';
import { Button } from '@/components/ui/button';

export function StarterCheck() {
  const [checked, setChecked] = useState(false);
  return (
    <section aria-label="Starter check" className="starter-check">
      <Button onClick={() => setChecked(true)}>Check interaction</Button>
      <p role="status" aria-live="polite">{checked ? 'React interaction works.' : 'Not checked yet.'}</p>
    </section>
  );
}
