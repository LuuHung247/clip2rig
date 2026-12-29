import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { expect, it, vi } from 'vitest';
import { Button } from './button';

it('does not submit a form unless explicitly configured', async () => {
  const submit = vi.fn(event => event.preventDefault());
  render(<form onSubmit={submit}><Button>Continue</Button></form>);
  await userEvent.click(screen.getByRole('button', { name: 'Continue' }));
  expect(submit).not.toHaveBeenCalled();
});

it('preserves native disabled behavior', async () => {
  const click = vi.fn();
  render(<Button disabled onClick={click}>Continue</Button>);
  await userEvent.click(screen.getByRole('button', { name: 'Continue' }));
  expect(click).not.toHaveBeenCalled();
});
